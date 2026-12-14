#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_track3_exits_and_plateau.py — Track 3: 7 exit trees, ±15% plateaus, A1..A4 & F064 audits."""
from __future__ import annotations

import json, math, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

W3_DIR = Path(__file__).resolve().parent
W2_DIR = W3_DIR.parent / "w2_patterns"
S5_DIR = W3_DIR.parent.parent / "rd_s5_3tier_nopromote_20261214"
for _p in (W3_DIR, S5_DIR / "transient_26h2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_exit_trees import _defer_close, _is_dt_locked_open, sim_exit_tree  # noqa: E402
from _w3_sub_and_exits import compute_sub_window_metrics  # noqa: E402
import _common_26h2 as c26  # noqa: E402

TREES = [
    "E1_T1_0925", "E2_T1_1455", "E3_MA5_BREAK", "E4_ZT_RIDE_93",
    "E5_SPIKE_TP7_SL6", "E6_ZT_RIDE_SL6", "E7_ZT93_SL6", "E8_T3_CLOSE",
]


def _sim_extra_trees(
    stk: dict[str, Any], b0: int, c6: str, tree_name: str,
    idx_m: dict[str, float], t10: list[str], t30: list[str], fee_rt: float = 0.0080,
) -> dict[str, Any]:
    dts, opens, highs, closes = stk["dates"], stk["open"], stk["high"], stk["close"]
    pcs, adj_c, qfs = stk["pre_close"], stk["adj_close"], stk["qfq_factor"]
    is_zt, is_dt, is_yz, mkt = stk["is_zt"], stk["is_dt"], stk["is_yz"], stk["mkt"]
    n = len(dts)
    if b0 + 1 >= n:
        return {"ok": False}
    if tree_name == "E8_T3_CLOSE":
        ex_k, ex_px, ex_hh, rsn = _defer_close(opens, highs, pcs, closes, is_dt, mkt, min(b0 + 3, n - 1), n)
        qf0 = float(qfs[b0]) if float(qfs[b0]) > 0 else 1.0
        qfe = float(qfs[ex_k]) if float(qfs[ex_k]) > 0 else 1.0
        buy_adj, ex_adj = float(opens[b0]) / qf0, ex_px / qfe
        nr = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
        segs = c26.build_daily_mtm_segs(dts, adj_c, b0, ex_k, buy_adj, ex_adj, fee_rt)
        return {"ok": True, "exit_date": str(dts[ex_k])[:10], "exit_hhmm": ex_hh, "net_ret": float(nr), "mtm": segs, "reason": f"T3_{rsn}"}
    if tree_name == "E7_ZT93_SL6":
        ex = c26.sim_zt_ride_93(dts, opens, highs, closes, adj_c, qfs, is_zt, is_dt, is_yz, b0, c6, idx_m, t10, t30, fee_rt, 8)
        if not ex["ok"]:
            return ex
        qf0 = float(qfs[b0]) if float(qfs[b0]) > 0 else 1.0
        buy_adj = float(opens[b0]) / qf0
        ed_i = stk["d2i"][ex["exit_date"]]
        for k in range(b0 + 1, ed_i + 1):
            qfk = float(qfs[k]) if float(qfs[k]) > 0 else 1.0
            op_r = (float(opens[k]) / qfk) / buy_adj - 1.0
            cl_r = (float(adj_c[k]) / buy_adj) - 1.0
            if (not _is_dt_locked_open(opens, highs, pcs, mkt, k)) and op_r <= -0.06:
                ex_k, ex_px, ex_hh, rsn = k, float(opens[k]), 925, "SL6_Open"
                break
            if cl_r <= -0.06:
                ex_k, ex_px, ex_hh, rsn = _defer_close(opens, highs, pcs, closes, is_dt, mkt, k, n)
                rsn = f"SL6_{rsn}"
                break
        else:
            return ex
        qfe = float(qfs[ex_k]) if float(qfs[ex_k]) > 0 else 1.0
        ex_adj = ex_px / qfe
        nr = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
        segs = c26.build_daily_mtm_segs(dts, adj_c, b0, ex_k, buy_adj, ex_adj, fee_rt)
        return {"ok": True, "exit_date": str(dts[ex_k])[:10], "exit_hhmm": ex_hh, "net_ret": float(nr), "mtm": segs, "reason": rsn}
    return sim_exit_tree(stk, b0, c6, tree_name, idx_m, t10, t30, fee_rt=fee_rt, max_hold=8, tp_pct=0.07, sl_pct=-0.06)


def _load_stk_and_abn(codes: set[str], ctx_m: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[list[str], list[str]]]]:
    cols = ["date", "code6", "mkt", "listed_days", "open", "high", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"]
    sfc = pq.read_table(c26.SFC_PQ, columns=cols, filters=[("code6", "in", sorted(codes))]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    _, rst_map = c26.compute_abn_series_for_codes(sfc, ctx_m["cal"], ctx_m["idx_maps"])
    stk_map: dict[str, dict[str, Any]] = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        ac = g["adj_close"].to_numpy(float)
        ma5 = pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float)
        stk_map[str(c6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": g["close"].to_numpy(float), "pre_close": g["pre_close"].to_numpy(float),
            "adj_close": ac, "qfq_factor": g["qfq_factor"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
            "ma5_adj": ma5, "mkt": str(g["mkt"].iloc[-1]),
        }
    return stk_map, rst_map


def _apply_exit_tree(df: pd.DataFrame, tree_name: str, stk_map: dict, rst_map: dict, idx_maps: dict) -> pd.DataFrame:
    bms = {"60": idx_maps["sh000002"], "00": idx_maps["sz399107"], "30": idx_maps["sz399102"], "68": idx_maps["sh000688"]}
    rows = []
    for r in df.to_dict("records"):
        c6 = str(r["code6"]).zfill(6)
        bd = str(r.get("buy_date", r.get("date", "")))[:10]
        stk = stk_map.get(c6)
        if not stk or bd not in stk["d2i"]:
            continue
        b0 = stk["d2i"][bd]
        t10, t30 = rst_map.get(c6, ([], []))
        idx_m = bms.get(c6[:2], bms["00"])
        ex = _sim_extra_trees(stk, b0, c6, tree_name, idx_m, t10, t30, fee_rt=0.0080)
        if not ex["ok"]:
            continue
        nr80 = float(ex["net_ret"])
        r2 = {
            "buy_date": bd, "sig_date": str(r.get("sig_date", r.get("t1_date", "")))[:10],
            "buy_hhmm": 925, "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"],
            "code6": c6, "name": str(r.get("name", "")), "score": float(r.get("score", 0.0)),
            "net_ret_080": nr80, "mtm_pairs_json": json.dumps(ex["mtm"]),
            "t1_mkt_t": float(r.get("t1_mkt_t", np.nan)),
        }
        rows.append(r2)
    return pd.DataFrame(rows)


def _eval_df_summary(df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float], target_wins: list[tuple[str, str, str]], n_slots: int = 1) -> dict[str, Any]:
    out = {}
    for wnm, lo, hi in target_wins:
        st = compute_sub_window_metrics(df, cal, c3_ret, lo, hi, n_slots=n_slots, lock_same_stock=True)
        out[f"{wnm}_n"] = st["exec_n"]
        out[f"{wnm}_wr"] = st["wr%"]
        out[f"{wnm}_dew"] = st["dew_avg80%"]
        out[f"{wnm}_80x"] = st["nav_80x"]
        out[f"{wnm}_120x"] = st["nav_120x"]
        out[f"{wnm}_150x"] = st["nav_150x"]
        out[f"{wnm}_st1"] = st["exTop1_80x"]
        out[f"{wnm}_mdd"] = st["mdd_80%"]
    return out


def main() -> None:
    t0 = time.time()
    ctx_m = c26.load_market_context()
    cal, c3_ret = ctx_m["cal"], ctx_m["c3_ret"]
    df_all = pd.read_parquet(W2_DIR / "top_candidates_trades.parquet")
    u = pd.read_parquet(W2_DIR / "_cache/univ_full_pit.parquet")
    u["buy_date"], u["sig_date"] = u["date"].astype(str).str[:10], u["t1_date"].astype(str).str[:10]

    # Preload stock OHLC & abn resets for all codes in top candidates + plateau neighborhoods
    c1_base = u[u["is_species1"] & (~u["is_shigh_d1"]) & u["buyable_open"] & u["a14_pass"] & (u["mkt"] == "20cm") & u["t1_ds_zt"].between(1, 7) & (u["t1_ret"] <= -0.05) & u["open_ret"].between(-0.095, -0.01)].copy()
    c3_base = u[u["is_species1"] & (~u["is_shigh_d1"]) & u["buyable_open"] & (~u["t1_zdjk_active"].fillna(False)) & (u["t1_reg_letter_10d"].fillna(0) == 0) & (u["t1_halt_10d"].fillna(0) == 0) & (~u["t1_tox_90d"].fillna(False)) & (u["t1_space_10d"] > 0.0) & u["t1_ds_zt"].between(2, 22) & (u["t1_min_abn_space"] > 0.0) & (u["t1_min_abn_space"] <= 15.0) & (u["t1_amt_vs_ma5"] <= 1.05) & u["open_ret"].between(-0.05, 0.03)].copy()
    c4_base = u[(~u["is_shigh_d1"]) & u["buyable_open"] & u["a14_pass"] & (u["t1_zydl_net_w"].fillna(0.0) > 0.0) & u["open_ret"].between(-0.03, 0.03)].copy()
    all_codes = set(df_all["code6"].astype(str).str.zfill(6)) | set(c1_base["code6"]) | set(c3_base["code6"]) | set(c4_base["code6"])
    stk_map, rst_map = _load_stk_and_abn(all_codes, ctx_m)

    wins_c1 = [("P1", "2021-11-01", "2024-12-31"), ("P2", "2025-01-01", "2025-12-31"), ("P3", "2026-01-01", "2026-12-11"), ("P4", "2026-07-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11"), ("ALL", "2021-11-01", "2026-12-11")]
    wins_tr = [("P1", "2021-11-01", "2024-12-31"), ("P2", "2025-01-01", "2025-12-31"), ("P3", "2026-01-01", "2026-12-11"), ("P4", "2026-07-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11")]

    # Part A: 8 Exit Trees on Top 3 (+ C3_A14)
    exit_rows = []
    top_sets = [
        ("C1_DeepDip", df_all[df_all["pattern_id"] == "C1_FamA_20cm_DeepDip_ZT93"].copy(), wins_c1),
        ("C1_DeepDip_GE13T", df_all[(df_all["pattern_id"] == "C1_FamA_20cm_DeepDip_ZT93") & (df_all["t1_mkt_t"] >= 1.3)].copy(), wins_c1),
        ("C3_AbnCtrl_Full", df_all[df_all["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy(), wins_tr),
        ("C3_AbnCtrl_A14", df_all[(df_all["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C") & df_all["a14_pass"]].copy(), wins_tr),
        ("C4_ZYDL_Flat", df_all[df_all["pattern_id"] == "C4_FamE_ZYDL_FlatOpen_T3C"].copy(), wins_tr),
    ]
    for cname, cdf, ws in top_sets:
        for tr in TREES:
            tdf = _apply_exit_tree(cdf, tr, stk_map, rst_map, ctx_m["idx_maps"])
            for ns in (1, 2):
                st_r = _eval_df_summary(tdf, cal, c3_ret, ws, n_slots=ns)
                exit_rows.append({"cand": cname, "tree": tr, "slots": ns, **st_r})

    # Part B: ±15% Parameter Neighborhood Plateaus (8+ per top candidate)
    plat_rows = []
    c1_grids = [
        ("BASE(ds5,drop-7,-8..-2)", 5, -0.07, -0.08, -0.02),
        ("N1(ds4,drop-6,-7..-1.5)", 4, -0.06, -0.07, -0.015),
        ("N2(ds6,drop-8,-9..-2.5)", 6, -0.08, -0.09, -0.025),
        ("N3(ds5,drop-6,-8..-2)", 5, -0.06, -0.08, -0.02),
        ("N4(ds5,drop-8,-8..-2)", 5, -0.08, -0.08, -0.02),
        ("N5(ds5,drop-7,-7..-1.7)", 5, -0.07, -0.07, -0.017),
        ("N6(ds5,drop-7,-9..-2.3)", 5, -0.07, -0.09, -0.023),
        ("N7(ds4,drop-7,-8..-2)", 4, -0.07, -0.08, -0.02),
        ("N8(ds6,drop-7,-8..-2)", 6, -0.07, -0.08, -0.02),
    ]
    for gnm, ds, drp, olo, ohi in c1_grids:
        sub = c1_base[c1_base["t1_ds_zt"].between(1, ds) & (c1_base["t1_ret"] <= drp) & c1_base["open_ret"].between(olo, ohi)].copy()
        sub["score"] = -sub["t1_ret"] * 100.0
        for tr in ("E4_ZT_RIDE_93", "E7_ZT93_SL6"):
            tdf = _apply_exit_tree(sub, tr, stk_map, rst_map, ctx_m["idx_maps"])
            plat_rows.append({"cand": "C1_DeepDip", "tree": tr, "grid": gnm, **_eval_df_summary(tdf, cal, c3_ret, wins_c1, n_slots=1)})

    c3_grids = [
        ("BASE(ds18,abn12,vol0.9,-4..2)", 18, 12.0, 0.90, -0.04, 0.02),
        ("N1(ds15,abn10.2,vol0.77,-3.4..1.7)", 15, 10.2, 0.77, -0.034, 0.017),
        ("N2(ds21,abn13.8,vol1.03,-4.6..2.3)", 21, 13.8, 1.03, -0.046, 0.023),
        ("N3(ds18,abn10.5,vol0.9,-4..2)", 18, 10.5, 0.90, -0.04, 0.02),
        ("N4(ds18,abn14.0,vol0.9,-4..2)", 18, 14.0, 0.90, -0.04, 0.02),
        ("N5(ds18,abn12,vol0.8,-4..2)", 18, 12.0, 0.80, -0.04, 0.02),
        ("N6(ds18,abn12,vol1.0,-4..2)", 18, 12.0, 1.00, -0.04, 0.02),
        ("N7(ds15,abn12,vol0.9,-3.5..1.5)", 15, 12.0, 0.90, -0.035, 0.015),
        ("N8(ds20,abn12,vol0.9,-4.5..2.5)", 20, 12.0, 0.90, -0.045, 0.025),
    ]
    for gnm, ds, abn, vol, olo, ohi in c3_grids:
        m = c3_base["t1_ds_zt"].between(3, ds) & (c3_base["t1_min_abn_space"] <= abn) & (c3_base["t1_amt_vs_ma5"] <= vol) & c3_base["open_ret"].between(olo, ohi)
        for cnm, mask in [("C3_AbnCtrl_Full", m), ("C3_AbnCtrl_A14", m & c3_base["a14_pass"])]:
            sub = c3_base[mask].copy()
            sub["score"] = 20.0 - sub["t1_min_abn_space"]
            tdf = _apply_exit_tree(sub, "E8_T3_CLOSE", stk_map, rst_map, ctx_m["idx_maps"])
            plat_rows.append({"cand": cnm, "tree": "E8_T3_CLOSE", "grid": gnm, **_eval_df_summary(tdf, cal, c3_ret, wins_tr, n_slots=1)})

    c4_grids = [
        ("BASE(net>0,-2..2)", 0.0, -0.02, 0.02),
        ("N1(net>0,-1.7..1.7)", 0.0, -0.017, 0.017),
        ("N2(net>0,-2.3..2.3)", 0.0, -0.023, 0.023),
        ("N3(net>500,-2..2)", 500.0, -0.02, 0.02),
        ("N4(net>1000,-2..2)", 1000.0, -0.02, 0.02),
        ("N5(net>0,-1.5..1.5)", 0.0, -0.015, 0.015),
        ("N6(net>0,-2.5..2.5)", 0.0, -0.025, 0.025),
        ("N7(net>500,-1.7..2.3)", 500.0, -0.017, 0.023),
    ]
    for gnm, nw, olo, ohi in c4_grids:
        sub = c4_base[(c4_base["t1_zydl_net_w"] > nw) & c4_base["open_ret"].between(olo, ohi)].copy()
        sub["score"] = sub["t1_zydl_net_w"]
        tdf = _apply_exit_tree(sub, "E8_T3_CLOSE", stk_map, rst_map, ctx_m["idx_maps"])
        plat_rows.append({"cand": "C4_ZYDL_Flat", "tree": "E8_T3_CLOSE", "grid": gnm, **_eval_df_summary(tdf, cal, c3_ret, wins_tr, n_slots=1)})

    # Part C: F064 Exclusion & C4 Non-Seat Replacement Check
    abl_rows = []
    for cnm, pid, ex_f064 in [
        ("C3_Full_All", "C3_FamC_AbnCtrl_Wave2_T3C", False),
        ("C3_Full_ExF064", "C3_FamC_AbnCtrl_Wave2_T3C", True),
        ("C4_ZYDL_All", "C4_FamE_ZYDL_FlatOpen_T3C", False),
        ("C4_ZYDL_ExF064", "C4_FamE_ZYDL_FlatOpen_T3C", True),
    ]:
        sub = df_all[df_all["pattern_id"] == pid].copy()
        if ex_f064:
            sub = sub[~sub["is_f064_pool"].fillna(False)].copy()
        abl_rows.append({"ablation": cnm, **_eval_df_summary(sub, cal, c3_ret, wins_tr, n_slots=1)})
    # Non-seat replacement for C4: LHB listed + flat open [-2%, +2%] + youzi_net > 0 + lasa < 15%
    c4_noseat = u[(~u["is_shigh_d1"]) & u["buyable_open"] & u["a14_pass"] & (u["t1_lhb_youzi_net_yi"].fillna(0) > 0.2) & (u["t1_lhb_lasa_buy_pct"].fillna(0) < 15.0) & u["open_ret"].between(-0.02, 0.02)].copy()
    c4_noseat["score"] = c4_noseat["t1_lhb_youzi_net_yi"]
    t_ns = _apply_exit_tree(c4_noseat, "E8_T3_CLOSE", stk_map, rst_map, ctx_m["idx_maps"])
    abl_rows.append({"ablation": "C4_NoSeat_Youzi02_Lasa15", **_eval_df_summary(t_ns, cal, c3_ret, wins_tr, n_slots=1)})

    pd.DataFrame(exit_rows).to_csv(W3_DIR / "track3_exit_trees.csv", index=False)
    pd.DataFrame(plat_rows).to_csv(W3_DIR / "track3_plateau.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(W3_DIR / "track3_f064_ablations.csv", index=False)
    print(f"[TRACK 3 DONE in {time.time()-t0:.1f}s]")
    ex_df = pd.DataFrame(exit_rows)
    print("\n=== TRACK 3: EXIT TREES (1-SLOT) ===")
    print(ex_df[ex_df["slots"] == 1][["cand", "tree", "P1_80x", "P2_80x", "P3_80x", "P4_80x", "E25_26_80x", "E25_26_120x", "E25_26_mdd", "ALL_80x", "ALL_mdd"]].to_string(index=False))
    print("\n=== TRACK 3: F064 & NON-SEAT ABLATIONS ===")
    print(pd.DataFrame(abl_rows)[["ablation", "P2_n", "P2_80x", "P3_n", "P3_wr", "P3_80x", "P3_120x", "P3_st1", "P4_80x", "E25_26_80x"]].to_string(index=False))


if __name__ == "__main__":
    main()


