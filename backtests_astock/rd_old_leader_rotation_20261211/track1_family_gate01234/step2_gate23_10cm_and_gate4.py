#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_gate23_10cm_and_gate4.py — Gate 2+3 smooth-ladder injection & Gate 4 ortho on 10cm strategies."""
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

from _t1_common import CACHE_DIR, OUT_DIR, SIM, W2A_DIR, load_sfc_panel
from _t1_gate23_helpers import calc_120bps_from_10cm_ev, calc_marginal_trade_stats, judge_ladder_gate23

if str(W2A_DIR) not in sys.path:
    sys.path.insert(0, str(W2A_DIR))
import _w2a_common as wc  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402

FACTORS_TO_TEST = [
    "R1_sw2_old_top_15_180",
    "R2_sw2_old_top_15_60",
    "R3_sw2_old_top_61_180",
    "R4_cmc_old_15_180",
    "R5_pure_consume_old_15_180",
    "R6_tech_mfg_old_15_180",
    "R7_fresh_in_active_sw2_180",
    "R7_fresh_in_active_sw2_500",
    "R8_overhead_trap_old",
    "R8_breakout_old",
    "R9_fresh_crowded_by_old",
    "R9_any_other_old_zt",
    "R10a_sub_old_15_180",
    "R10a_sub_fresh",
    "R10b_kpl_old_15_180",
    "R10b_kpl_fresh",
]

LADDER_10CM = [
    ("POS_+5", 5.0),
    ("POS_+10", 10.0),
    ("POS_+15", 15.0),
    ("POS_+25", 25.0),
    ("REV_-5", -5.0),
    ("REV_-10", -10.0),
    ("REV_-15", -15.0),
    ("REV_-25", -25.0),
    ("REV_VETO", -9999.0),
]


def _build_sig_lu(fdf: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Build compact (sig_date, code6) -> factor array lookup for fast attachment."""
    dts = fdf["date"].tolist()
    c6s = fdf["code6"].tolist()
    mat = fdf[FACTORS_TO_TEST].to_numpy(np.int8)
    return {(dts[i], c6s[i]): mat[i] for i in range(len(dts))}


def _attach_mat(df: pd.DataFrame, sig_col: str, c6_col: str, lu: dict[tuple[str, str], np.ndarray], prev_map: dict[str, str] | None = None) -> np.ndarray:
    if prev_map is not None:
        sds = [prev_map.get(str(x)[:10], "") for x in df[sig_col]]
    else:
        sds = df[sig_col].astype(str).str[:10].tolist()
    c6s = df[c6_col].astype(str).str.zfill(6).tolist()
    z = np.zeros(len(FACTORS_TO_TEST), dtype=np.int8)
    arr = np.vstack([lu.get((sd, c6), z) for sd, c6 in zip(sds, c6s)]) if len(sds) else np.zeros((0, len(FACTORS_TO_TEST)), dtype=np.int8)
    return arr


def _pack_row(strat: str, factor: str, variant: str, ev: dict[str, Any], base_tdf: pd.DataFrame | None, cal: list[str]) -> dict[str, Any]:
    row = s1._flatten_ev(strat, variant, ev, base_tdf)
    row["factor"] = factor
    for ep, sh in [("P1_21_24", "21_24"), ("P2_2025", "25"), ("P5_26_ALL", "26"), ("P6_5Y", "5Y")]:
        row[f"{sh}_wr80"] = ev[ep]["wr80"]
        row[f"{sh}_plr80"] = ev[ep]["plr80"]
    row.update(calc_120bps_from_10cm_ev(ev, cal))
    row.update(calc_marginal_trade_stats(base_tdf, ev["_picked"], "dt", "c6", "net_ret_080"))
    return row


def run_1to2_and_2to3(
    lu: dict[tuple[str, str], np.ndarray], s42: dict, ra_full: dict, p_trib: dict,
    tf30_12: dict, tf80_12: dict, df_d18: pd.DataFrame,
) -> tuple[list[dict], list[dict], list[dict]]:
    cal = s42["cal"]
    rows, verdicts, g4_rows = [], [], []

    # 1. 1to2
    print("  [1to2] Loading cache...", flush=True)
    d12 = pickle.load(open(W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    mh = _attach_mat(hf, "dt_str", "c6", lu)
    mt = _attach_mat(tf, "sig_date", "c6", lu)
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)

    ev0 = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
    b0_tdf = ev0["_picked"]
    base_12 = _pack_row("1to2", "BASE", "00_BASE", ev0, None, cal)
    print(f"  [1to2 BASE] n={base_12['5Y_n']} 21-24={base_12['21_24_nav80']}x 25={base_12['25_nav80']}x 26={base_12['26_nav80']}x 5Y={base_12['5Y_nav80']}x", flush=True)

    # Gate 4 for 1to2
    for fi, fname in enumerate(FACTORS_TO_TEST):
        fv = mh[:, fi].astype(float)
        for col in d12["atom_cols"]:
            av = hf[col].fillna(0.0).to_numpy(float)
            if np.std(fv) < 1e-12 or np.std(av) < 1e-12:
                continue
            corr = float(np.corrcoef(fv, av)[0, 1])
            fb, ab = fv != 0, av != 0
            u = int((fb | ab).sum())
            jacc = int((fb & ab).sum()) / u if u > 0 else 0.0
            g4_rows.append({"strategy": "1to2", "factor": fname, "atom_col": col, "corr": round(corr, 4), "abs_corr": round(abs(corr), 4), "jaccard": round(jacc, 4), "flag_dup": bool(abs(corr) >= 0.60 or jacc >= 0.70)})

    eval_order = [("POS_+25", 25.0), ("POS_+15", 15.0), ("POS_+10", 10.0), ("POS_+5", 5.0), ("REV_-5", -5.0), ("REV_-10", -10.0), ("REV_-15", -15.0), ("REV_-25", -25.0), ("REV_VETO", -9999.0)]
    for fi, fname in enumerate(FACTORS_TO_TEST):
        vh, vt = mh[:, fi].astype(float), mt[:, fi].astype(float)
        res_map = {}
        for vname, w in eval_order:
            dh, dt_ = vh * w, vt * w
            ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0 + dh, sp_h0, nt3_h0 + dh, sc_t0 + dt_, sp_t0, nt3_t0 + dt_)
            res_map[vname] = _pack_row("1to2", fname, vname, ev, b0_tdf, cal)
        f_rows = [base_12] + [res_map[vn] for vn, _ in LADDER_10CM]
        rows.extend(f_rows)
        vd = judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")
        verdicts.append({"strategy": "1to2", "factor": fname, **vd})
    del d12

    # 2. 2to3
    print("  [2to3] Loading cache...", flush=True)
    d23 = pickle.load(open(W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
    h2, t2 = d23["df_h"], d23["df_tf"]
    m2h = _attach_mat(h2, "sig_date", "c6", lu)
    m2t = _attach_mat(t2, "sig_date", "c6", lu)
    s2h0, s2t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
    ev20 = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0, s2t0)
    b20_tdf = ev20["_picked"]
    base_23 = _pack_row("2to3", "BASE", "00_BASE", ev20, None, cal)
    print(f"  [2to3 BASE] n={base_23['5Y_n']} 21-24={base_23['21_24_nav80']}x 25={base_23['25_nav80']}x 26={base_23['26_nav80']}x 5Y={base_23['5Y_nav80']}x", flush=True)

    for fi, fname in enumerate(FACTORS_TO_TEST):
        fv = m2h[:, fi].astype(float)
        for col in d23["atom_cols"]:
            av = h2[col].fillna(0.0).to_numpy(float)
            if np.std(fv) < 1e-12 or np.std(av) < 1e-12:
                continue
            corr = float(np.corrcoef(fv, av)[0, 1])
            fb, ab = fv != 0, av != 0
            u = int((fb | ab).sum())
            jacc = int((fb & ab).sum()) / u if u > 0 else 0.0
            g4_rows.append({"strategy": "2to3", "factor": fname, "atom_col": col, "corr": round(corr, 4), "abs_corr": round(abs(corr), 4), "jaccard": round(jacc, 4), "flag_dup": bool(abs(corr) >= 0.60 or jacc >= 0.70)})

    for fi, fname in enumerate(FACTORS_TO_TEST):
        vh, vt = m2h[:, fi].astype(float), m2t[:, fi].astype(float)
        res_map = {}
        for vname, w in eval_order:
            ev = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0 + vh * w, s2t0 + vt * w)
            res_map[vname] = _pack_row("2to3", fname, vname, ev, b20_tdf, cal)
        f_rows = [base_23] + [res_map[vn] for vn, _ in LADDER_10CM]
        rows.extend(f_rows)
        vd = judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")
        verdicts.append({"strategy": "2to3", "factor": fname, **vd})
    del d23
    return rows, verdicts, g4_rows


def run_3to4_and_4to5(lu: dict[tuple[str, str], np.ndarray], s42: dict, prev_map: dict[str, str]) -> tuple[list[dict], list[dict], list[dict]]:
    cal = s42["cal"]
    rows, verdicts, g4_rows = [], [], []

    # 3. 3to4 (both Wave2A base and S4.5 production DropT17+pos20<=0.50)
    d34 = pickle.load(open(W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
    df34 = d34["df_all"]
    m34 = _attach_mat(df34, "sig_date", "c6", lu)
    sc34_w2a = df34["base_sc"].to_numpy(float)
    sc34_s45 = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"] + np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)

    for fi, fname in enumerate(FACTORS_TO_TEST):
        fv = m34[:, fi].astype(float)
        for col in d34["atom_cols"]:
            av = df34[col].fillna(0.0).to_numpy(float)
            if np.std(fv) < 1e-12 or np.std(av) < 1e-12:
                continue
            corr = float(np.corrcoef(fv, av)[0, 1])
            fb, ab = fv != 0, av != 0
            u = int((fb | ab).sum())
            jacc = int((fb & ab).sum()) / u if u > 0 else 0.0
            g4_rows.append({"strategy": "3to4", "factor": fname, "atom_col": col, "corr": round(corr, 4), "abs_corr": round(abs(corr), 4), "jaccard": round(jacc, 4), "flag_dup": bool(abs(corr) >= 0.60 or jacc >= 0.70)})

    for sname, sc0 in [("3to4", sc34_w2a), ("3to4_S45", sc34_s45)]:
        evb = s1.eval_3to4_variant(d34, s42, sc0)
        b_tdf = evb["_picked"]
        b_row = _pack_row(sname, "BASE", "00_BASE", evb, None, cal)
        print(f"  [{sname} BASE] n={b_row['5Y_n']} 21-24={b_row['21_24_nav80']}x 25={b_row['25_nav80']}x 26={b_row['26_nav80']}x 5Y={b_row['5Y_nav80']}x", flush=True)
        for fi, fname in enumerate(FACTORS_TO_TEST):
            v = m34[:, fi].astype(float)
            f_rows = [b_row]
            for vn, w in LADDER_10CM:
                ev = s1.eval_3to4_variant(d34, s42, sc0 + v * w)
                f_rows.append(_pack_row(sname, fname, vn, ev, b_tdf, cal))
            rows.extend(f_rows)
            vd = judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")
            verdicts.append({"strategy": sname, "factor": fname, **vd})
    del d34

    # 4. 4to5 (both Wave2A base and S4.5 production Drop lh3+obc + HalfQuant)
    d45 = pickle.load(open(W2A_DIR / "_cache/w2a_4to5_data.pkl", "rb"))
    df45 = d45["df_all"]
    m45 = _attach_mat(df45, "dt", "c6", lu, prev_map=prev_map)
    sc45_w2a = df45["base_sc"].to_numpy(float)
    sc45_s45 = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)

    for fi, fname in enumerate(FACTORS_TO_TEST):
        fv = m45[:, fi].astype(float)
        for col in d45["atom_cols"]:
            av = df45[col].fillna(0.0).to_numpy(float)
            if np.std(fv) < 1e-12 or np.std(av) < 1e-12:
                continue
            corr = float(np.corrcoef(fv, av)[0, 1])
            fb, ab = fv != 0, av != 0
            u = int((fb | ab).sum())
            jacc = int((fb & ab).sum()) / u if u > 0 else 0.0
            g4_rows.append({"strategy": "4to5", "factor": fname, "atom_col": col, "corr": round(corr, 4), "abs_corr": round(abs(corr), 4), "jaccard": round(jacc, 4), "flag_dup": bool(abs(corr) >= 0.60 or jacc >= 0.70)})

    for sname, sc0 in [("4to5", sc45_w2a), ("4to5_S45", sc45_s45)]:
        evb = s1.eval_4to5_variant(d45, s42, sc0)
        b_tdf = evb["_picked"]
        b_row = _pack_row(sname, "BASE", "00_BASE", evb, None, cal)
        print(f"  [{sname} BASE] n={b_row['5Y_n']} 21-24={b_row['21_24_nav80']}x 25={b_row['25_nav80']}x 26={b_row['26_nav80']}x 5Y={b_row['5Y_nav80']}x", flush=True)
        for fi, fname in enumerate(FACTORS_TO_TEST):
            v = m45[:, fi].astype(float)
            f_rows = [b_row]
            for vn, w in LADDER_10CM:
                ev = s1.eval_4to5_variant(d45, s42, sc0 + v * w)
                f_rows.append(_pack_row(sname, fname, vn, ev, b_tdf, cal))
            rows.extend(f_rows)
            vd = judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")
            verdicts.append({"strategy": sname, "factor": fname, **vd})
    del d45
    return rows, verdicts, g4_rows


def main() -> None:
    t0 = time.time()
    print("[Step2] Loading 10cm common bundles & PIT factor lookup...", flush=True)
    fdf = pd.read_parquet(CACHE_DIR / "pit_old_leader_10f.parquet")
    dts_all = sorted(fdf["date"].unique().tolist())
    prev_map = {dts_all[i]: dts_all[i - 1] for i in range(1, len(dts_all))}
    lu = _build_sig_lu(fdf)
    del fdf

    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")

    r1, v1, g4_1 = run_1to2_and_2to3(lu, s42, ra_full, p_trib, tf30_12, tf80_12, df_d18)
    r2, v2, g4_2 = run_3to4_and_4to5(lu, s42, prev_map)

    all_rows = r1 + r2
    all_vd = v1 + v2
    all_g4 = g4_1 + g4_2
    pd.DataFrame(all_rows).to_csv(OUT_DIR / "gate23_10cm.csv", index=False)
    pd.DataFrame(all_g4).to_csv(CACHE_DIR / "gate4_10cm_part.csv", index=False)
    (CACHE_DIR / "gate23_10cm_verdicts.json").write_text(json.dumps(all_vd, ensure_ascii=False, indent=2), encoding="utf-8")

    passes = [x for x in all_vd if x["pass"]]
    print(f"[Step2 DONE in {time.time()-t0:.1f}s] rows={len(all_rows)} passes={len(passes)}", flush=True)
    for x in passes:
        print("  PASS:", x["strategy"], x["factor"], x["passing_variants"])
    near = [x for x in all_vd if (not x["pass"]) and x["passing_variants"]]
    print(f"  Near/flagged (has passing variant but flagged): {len(near)}")
    for x in near[:15]:
        print("  FLAG:", x["strategy"], x["factor"], x["passing_variants"], x["flags"])


if __name__ == "__main__":
    main()
