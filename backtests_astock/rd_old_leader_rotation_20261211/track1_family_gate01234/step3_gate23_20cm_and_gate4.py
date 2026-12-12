#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate23_20cm_and_gate4.py — Gate 2+3 smooth-ladder injection & Gate 4 ortho on 20cm L4(F061)/L2/L1."""
from __future__ import annotations

import json
import pickle
import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _t1_common import CACHE_DIR, OUT_DIR, SFC_PQ, W2B_DIR
from _t1_gate23_helpers import calc_marginal_trade_stats, judge_ladder_gate23
from step2_gate23_10cm_and_gate4 import FACTORS_TO_TEST, _attach_mat, _build_sig_lu

if str(W2B_DIR) not in sys.path:
    sys.path.insert(0, str(W2B_DIR))
import _w2b_lib as w2b  # noqa: E402
import _u31_sim_lib as sl_u  # noqa: E402

LADDER_20CM = [
    ("POS_+3", 3.0),
    ("POS_+5", 5.0),
    ("POS_+8", 8.0),
    ("REV_-3", -3.0),
    ("REV_-5", -5.0),
    ("REV_-8", -8.0),
    ("REV_VETO", -9999.0),
]

L4_INTERNAL_COLS = [
    "prev_zt_cnt_20d", "prev_zt_cnt_60d", "prev_zt_cnt_120d", "prev_streak",
    "b1_250", "old_kpl180_hit", "old_d10_max_streak", "old_plate_prev_zt_cnt",
    "sw2_max_stk", "kpl_max_stk", "sec_max_stk", "prev_real_free_mcap_yi",
    "prev_seal_ratio", "prev_lhb_inst_net_yi", "prev_ret_3d",
]
L2_INTERNAL_COLS = [
    "prev_zt_cnt_20d", "prev_zt_cnt_60d", "prev_zt_cnt_120d", "prev_big10_cnt_60d",
    "prev_big10_cnt_120d", "kpl180_hit", "kpl365_hit", "sw2_max_stk", "kpl_max_stk",
    "sec_max_stk", "fund_same_chg", "hn_chg_pct", "brok_orgs90", "sv_org_60d",
    "prev_amt_ratio_20d", "prev_turn_pct", "rzye_chg20",
]
L1_INTERNAL_COLS = [
    "prev_zt_cnt_20d", "prev_zt_cnt_60d", "prev_zt_cnt_120d", "old_kpl180_hit",
    "old_d10_max_streak", "old_plate_prev_zt_cnt", "sw2_max_stk", "kpl_max_stk",
    "sec_max_stk", "sm_days_since_burst", "sm_active_streak", "top3_sov_sw2_5d",
]


def _eval_20cm_leg(
    leg: str, factor: str, variant: str, df: pd.DataFrame,
    sc: np.ndarray, km: np.ndarray, pack: dict[str, Any],
    base_pk: pd.DataFrame | None = None, thr: float = 70.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    mask = km & (sc >= thr) & df["ret_use"].notna()
    sub = df.loc[mask].copy()
    if sub.empty:
        cands = pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
    else:
        cands = pd.DataFrame({
            "dt": sub["dt"].astype(str).str[:10],
            "exit_dt": sub["ed_use"].astype(str).str[:10],
            "hhmm": 925,
            "c6": sub["c6"].astype(str).str.zfill(6),
            "name": sub["name"].astype(str),
            "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
            "score": sc[mask].astype(float),
            "tie_bps": sub["tie_bps"].fillna(0.0).astype(float),
            "buy_ao": sub["adj_open"].astype(float),
            "leg": leg,
        }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["dt", "c6"])
    ev = w2b.calc_slot1_5y_metrics(cands, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"], keep_picked=True)
    row: dict[str, Any] = {"leg": leg, "factor": factor, "variant": variant}
    for ep in ("Y21_24", "Y2025", "IS_21_25", "OOS_2026", "LAST_2Y", "FULL_5Y"):
        for k, v in ev[ep].items():
            if k != "_picked80":
                row[f"{ep}_{k}"] = v
    # 120bps across key epochs
    for ep, lo, hi in [("Y21_24", "2021-01-04", "2024-12-31"), ("Y2025", "2025-01-01", "2025-12-31"),
                       ("OOS_2026", "2026-01-01", "2026-12-03"), ("FULL_5Y", "2021-01-04", "2026-12-03")]:
        cal = [d for d in pack["all_dts"] if lo <= d <= hi]
        cs = cands[(cands["dt"] >= lo) & (cands["dt"] <= hi)].copy() if not cands.empty else cands
        r120 = sl_u.simulate_unified_slots(cs, cal, pack["adjc"], pack["csi300"], pack["csi1000"], n_slots=1, fee_bps=120.0, mode="fifo")
        row[f"{ep}_nav120x"] = round(float(r120["nav"]), 4)
    pk = ev["FULL_5Y"]["_picked80"]
    row.update(calc_marginal_trade_stats(base_pk, pk, "dt", "c6", "net_ret"))
    return row, pk


def _add_20cm_plr(row: dict[str, Any], pk: pd.DataFrame) -> None:
    for ep, lo, hi in [("Y21_24", "2021-01-04", "2024-12-31"), ("Y2025", "2025-01-01", "2025-12-31"),
                       ("OOS_2026", "2026-01-01", "2026-12-03"), ("FULL_5Y", "2021-01-04", "2026-12-03")]:
        if pk is None or pk.empty:
            row[f"{ep}_plr80"] = 0.0
            continue
        r = pk.loc[(pk["dt"] >= lo) & (pk["dt"] <= hi), "net_ret"].to_numpy(float)
        w, l = r[r > 0], r[r <= 0]
        row[f"{ep}_plr80"] = round(float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else (9.99 if len(w) else 0.0), 2)


def main() -> None:
    t0 = time.time()
    print("[Step3] Loading w2b cache, margin_elig & PIT factor lookup...", flush=True)
    fdf = pd.read_parquet(CACHE_DIR / "pit_old_leader_10f.parquet")
    lu = _build_sig_lu(fdf)
    del fdf

    pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    sfc_m = pd.read_parquet(SFC_PQ, columns=["date", "code6", "margin_elig"])
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    sfc_m["code6"] = sfc_m["code6"].astype(str).str.zfill(6)

    # 1. L4 (F061 S4.5 hard gate, plus full S4.5 slopes, plus pre-F061 S4.4 ref)
    l4 = pack["l4"].copy().reset_index(drop=True)
    l4["sd"] = l4["sig_date"].astype(str).str[:10]
    l4["c6s"] = l4["c6"].astype(str).str.zfill(6)
    l4 = l4.merge(sfc_m, left_on=["sd", "c6s"], right_on=["date", "code6"], how="left")
    km_l4_s44 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    km_l4_f061 = km_l4_s44 & l4["margin_elig"].fillna(False).to_numpy(bool)
    sc_l4_0 = l4["old_score_uni"].to_numpy(float)
    sr = l4["prev_seal_ratio"].to_numpy(float)
    yz = l4["mkt20_yz0925"].to_numpy(float)
    d_l4_s45 = ((np.where(sr < 0.10, 0.0, np.interp(sr, [0.10, 0.15], [-2.5, -5.0])) - np.where(sr >= 0.10, -5.0, 0.0))
                + (np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0)) - np.where(yz >= 1.0, -5.0, 0.0))) / 6.324420882616706 * 10.0
    sc_l4_s45 = sc_l4_0 + d_l4_s45

    # 2. L2 (Live C2)
    l2 = pack["l2"].copy().reset_index(drop=True)
    f_same = l2["fund_same_chg"].fillna(0.0).to_numpy(float)
    hn = l2["hn_chg_pct"].fillna(0.0).to_numpy(float)
    br = l2["brok_orgs90"].fillna(0.0).to_numpy(float)
    sc2_0 = l2["old_score_uni"].to_numpy(float)
    sc_l2 = np.where((hn >= 10.0) | (br >= 2.0), np.where(sc2_0 >= 70.0, np.maximum(70.01, sc2_0 - 5.0), sc2_0 - 5.0), sc2_0)
    km_l2 = (f_same < 8.0)

    # 3. L1
    l1 = pack["l1"].copy().reset_index(drop=True)
    km_l1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    sc_l1 = l1["old_score_uni"].to_numpy(float)

    legs = [
        ("L4_F061", l4, sc_l4_0, km_l4_f061, L4_INTERNAL_COLS),
        ("L4_S45", l4, sc_l4_s45, km_l4_f061, []),
        ("L4_S44_preF061", l4, sc_l4_0, km_l4_s44, []),
        ("L2_C2", l2, sc_l2, km_l2, L2_INTERNAL_COLS),
        ("L1", l1, sc_l1, km_l1, L1_INTERNAL_COLS),
    ]

    all_rows, verdicts, g4_20 = [], [], []
    for leg_nm, df_l, sc0, km, int_cols in legs:
        ml = _attach_mat(df_l, "sig_date", "c6", lu)
        b_row, b_pk = _eval_20cm_leg(leg_nm, "BASE", "00_BASE", df_l, sc0, km, pack, None)
        _add_20cm_plr(b_row, b_pk)
        print(f"  [{leg_nm:14s} BASE] n={b_row['FULL_5Y_n']:3d} 21-24={b_row['Y21_24_nav80x']:.2f}x 25={b_row['Y2025_nav80x']:.2f}x 26={b_row['OOS_2026_nav80x']:.2f}x 5Y={b_row['FULL_5Y_nav80x']:.2f}x", flush=True)

        if leg_nm == "L1":
            # Bare threshold-lowering baselines on L1 (anti-Trap T9)
            for thr_b in (69.0, 68.0, 67.0, 65.0, 62.0):
                tr, tpk = _eval_20cm_leg("L1", "BARE_THR_BASE", f"THR_{thr_b:.0f}", df_l, sc0, km, pack, b_pk, thr=thr_b)
                _add_20cm_plr(tr, tpk)
                all_rows.append(tr)
                print(f"    [L1 bare thr={thr_b:.0f}] n={tr['FULL_5Y_n']:3d} 21-24={tr['Y21_24_nav80x']:.2f}x 25={tr['Y2025_nav80x']:.2f}x 26={tr['OOS_2026_nav80x']:.2f}x 5Y={tr['FULL_5Y_nav80x']:.2f}x (add={tr['add_n']})", flush=True)

        for fi, fname in enumerate(FACTORS_TO_TEST):
            fv = ml[:, fi].astype(float)
            for col in int_cols:
                if col not in df_l.columns:
                    continue
                av = pd.to_numeric(df_l[col], errors="coerce").fillna(0.0).to_numpy(float)
                if np.std(fv) < 1e-12 or np.std(av) < 1e-12:
                    continue
                corr = float(np.corrcoef(fv, av)[0, 1])
                fb, ab = fv != 0, av != 0
                u = int((fb | ab).sum())
                jacc = int((fb & ab).sum()) / u if u > 0 else 0.0
                g4_20.append({"strategy": leg_nm, "factor": fname, "atom_col": col, "corr": round(corr, 4), "abs_corr": round(abs(corr), 4), "jaccard": round(jacc, 4), "flag_dup": bool(abs(corr) >= 0.60 or jacc >= 0.70)})

            f_rows = [b_row]
            for vn, w in LADDER_20CM:
                r, pk = _eval_20cm_leg(leg_nm, fname, vn, df_l, sc0 + fv * w, km, pack, b_pk)
                _add_20cm_plr(r, pk)
                f_rows.append(r)
            all_rows.extend(f_rows)
            vd = judge_ladder_gate23(pd.DataFrame(f_rows), "Y21_24_nav80x", "Y2025_nav80x", "OOS_2026_nav80x", "FULL_5Y_nav80x", "FULL_5Y_mdd80%")
            verdicts.append({"strategy": leg_nm, "factor": fname, **vd})

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "gate23_20cm.csv", index=False)
    (CACHE_DIR / "gate23_20cm_verdicts.json").write_text(json.dumps(verdicts, ensure_ascii=False, indent=2), encoding="utf-8")

    # Merge Gate 4 10cm + 20cm into gate4_ortho.csv
    g4_10_p = CACHE_DIR / "gate4_10cm_part.csv"
    g4_parts = [pd.DataFrame(g4_20)]
    if g4_10_p.exists():
        g4_parts.insert(0, pd.read_csv(g4_10_p))
    g4_all = pd.concat(g4_parts, ignore_index=True).sort_values(["abs_corr", "jaccard"], ascending=[False, False])
    g4_all.to_csv(OUT_DIR / "gate4_ortho.csv", index=False)

    passes = [x for x in verdicts if x["pass"]]
    print(f"[Step3 DONE in {time.time()-t0:.1f}s] 20cm rows={len(all_rows)} passes={len(passes)} | g4 rows={len(g4_all)}", flush=True)
    for x in passes:
        print("  PASS:", x["strategy"], x["factor"], x["passing_variants"])
    near = [x for x in verdicts if (not x["pass"]) and x["passing_variants"]]
    print(f"  Near/flagged: {len(near)}")
    for x in near[:15]:
        print("  FLAG:", x["strategy"], x["factor"], x["passing_variants"], x["flags"])


if __name__ == "__main__":
    main()
