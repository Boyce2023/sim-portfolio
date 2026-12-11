#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_eval_matrix_and_paired_exits.py — Evaluate 9 entry rules x 4 exits across all 6 S4.5 edge legs."""
from __future__ import annotations

import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _l2_common as lc  # noqa: E402
import _l2_signals_and_exits as lse  # noqa: E402


def _eval_leg(
    leg_lbl: str, df_leg: pd.DataFrame, bars_src: dict[tuple[str, str], np.ndarray],
    sfc_idx: dict[str, Any], pit_only: bool = True,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]], dict[str, dict[str, int]], int]:
    sub = df_leg[df_leg["pit_a1_a4_ok"].astype(bool)].copy() if pit_only else df_leg.copy()
    stk_map = sfc_idx["stk"]
    miss_zt: dict[str, dict[str, int]] = {er: defaultdict(int) for er in lse.ENTRY_RULES}
    miss_dt: dict[str, dict[str, int]] = {er: defaultdict(int) for er in lse.ENTRY_RULES}
    rows: list[dict[str, Any]] = []
    n_5m = 0

    for r in sub.itertuples(index=False):
        c6, bd = str(r.code6).zfill(6), str(r.buy_date)[:10]
        arr = bars_src.get((c6, bd))
        if arr is None or c6 not in stk_map:
            continue
        n_5m += 1
        opx = float(r.open_px)
        hits = lse.eval_entries_causal(arr, float(r.pre_close), opx, bool(r.is_20cm))
        for er, info in hits.items():
            if info["status"] == "MISS_ZT":
                miss_zt[er][bd] += 1
                continue
            if info["status"] == "MISS_DT":
                miss_dt[er][bd] += 1
                continue
            ex_map = lse.sim_4_exits(stk_map[c6], c6, bd, float(info["buy_px"]), bars_src)
            if ex_map is None:
                continue
            vs_open = float(info["buy_px"]) / opx - 1.0 if opx > 0 else 0.0
            for xr, ex in ex_map.items():
                rows.append({
                    "leg": leg_lbl, "entry_rule": er, "exit_rule": xr,
                    "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
                    "score": float(r.score), "open_pct": float(r.open_pct), "is_20cm": bool(r.is_20cm),
                    "sig_hhmm": int(info["sig_hhmm"]), "buy_hhmm": int(info["buy_hhmm"]),
                    "buy_px": float(info["buy_px"]), "open_px": opx, "vs_open_pct": vs_open,
                    "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]), "exit_px": float(ex["exit_px"]),
                    "dt_carry": bool(ex["dt_carry"]), "t0_zt": bool(ex["t0_zt"]), "t1_5m_used": bool(ex["t1_5m_used"]),
                    "net_ret_080": float(ex["net_ret_080"]), "net_ret_120": float(ex["net_ret_120"]),
                    "t0_c_to_ex80": float(ex["t0_c_to_ex80"]),
                    "mtm_080": ex["mtm_080"], "mtm_120": ex["mtm_120"],
                })
    return pd.DataFrame(rows), miss_zt, miss_dt, n_5m


def _summarize_leg(
    leg_lbl: str, n_elig: int, n_5m: int, df_tr: pd.DataFrame,
    miss_zt: dict[str, dict[str, int]], miss_dt: dict[str, dict[str, int]],
    cal_all: list[str], hs300_map: dict[str, float],
) -> list[dict[str, Any]]:
    splits = lc.SPLITS_A + [s for s in lc.SPLITS_B if s[0] != "26_OOS"] + [("ALL", "2021-01-01", "2026-12-10")]
    out: list[dict[str, Any]] = []
    for er in lse.ENTRY_RULES:
        sub_e = df_tr[df_tr["entry_rule"] == er] if not df_tr.empty else pd.DataFrame()
        mz, md = miss_zt[er], miss_dt[er]
        for xr in lse.EXIT_RULES:
            sub_x = sub_e[sub_e["exit_rule"] == xr] if not sub_e.empty else pd.DataFrame()
            rec: dict[str, Any] = {"leg": leg_lbl, "entry_rule": er, "exit_rule": xr, "elig_n": n_elig, "cov_5m_n": n_5m}
            for sp_lbl, lo, hi in splits:
                m = lc.calc_d15_split_metrics if hasattr(lc, "calc_d15_split_metrics") else lse.calc_d15_split_metrics(sub_x, mz, md, cal_all, hs300_map, lo, hi)
                for k, v in m.items():
                    rec[f"{sp_lbl}_{k}"] = v
            rec["tri_split_pass"] = bool(
                rec["21_23_IS_slot_n"] >= 3 and rec["24_25_VAL_slot_n"] >= 3 and rec["26_OOS_slot_n"] >= 2
                and rec["21_23_IS_slot_80x"] > 1.0 and rec["24_25_VAL_slot_80x"] > 1.0 and rec["26_OOS_slot_80x"] > 1.0
                and rec["ALL_slot_120x"] > 1.0 and rec["ALL_stripTop1_80x"] > 1.0 and rec["ALL_net_ex300_x"] > 0.0
            )
            out.append(rec)
    return out


def _calc_paired_exit_and_open_deltas(tdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if tdf.empty:
        return pd.DataFrame(), pd.DataFrame()
    piv = tdf.pivot_table(index=["leg", "entry_rule", "buy_date", "code6", "t0_zt"], columns="exit_rule", values="net_ret_080", aggfunc="first").reset_index()
    ex_rows = []
    for leg, grp in piv.groupby("leg", sort=False):
        if "X3_T1Close" not in grp.columns:
            continue
        base = grp["X3_T1Close"].to_numpy(float) * 100.0
        for cmp_col in ("X1_T1Open", "X2_T1_1030", "X4_ZTRide_ElseT1Cut"):
            if cmp_col not in grp.columns:
                continue
            diff = grp[cmp_col].to_numpy(float) * 100.0 - base
            m_zt = grp["t0_zt"].to_numpy(bool)
            ex_rows.append({
                "leg": leg, "compare": f"{cmp_col}_minus_X3_T1Close", "n_paired": len(grp),
                "mean_diff_pp": round(float(np.nanmean(diff)), 3),
                "win_vs_X3%": round(float(np.nanmean(diff > 0) * 100.0), 1),
                "n_t0_zt": int(m_zt.sum()),
                "diff_t0_zt_pp": round(float(np.nanmean(diff[m_zt])), 3) if m_zt.any() else np.nan,
                "n_t0_nonzt": int((~m_zt).sum()),
                "diff_t0_nonzt_pp": round(float(np.nanmean(diff[~m_zt])), 3) if (~m_zt).any() else np.nan,
            })

    # Paired vs B0_0925_OpenDirect per (leg, exit_rule, entry_rule)
    op_rows = []
    for (leg, xr), grp in tdf.groupby(["leg", "exit_rule"], sort=False):
        p2 = grp.pivot_table(index=["buy_date", "code6"], columns="entry_rule", values="net_ret_080", aggfunc="first")
        if "B0_0925_OpenDirect" not in p2.columns:
            continue
        for er in lse.ENTRY_RULES:
            if er == "B0_0925_OpenDirect" or er not in p2.columns:
                continue
            sub = p2[["B0_0925_OpenDirect", er]].dropna()
            if sub.empty:
                continue
            d_pp = (sub[er] - sub["B0_0925_OpenDirect"]).to_numpy(float) * 100.0
            op_rows.append({
                "leg": leg, "exit_rule": xr, "entry_rule": er, "n_paired": len(sub),
                "entry_mean%": round(float(sub[er].mean() * 100.0), 2),
                "b0_mean%": round(float(sub["B0_0925_OpenDirect"].mean() * 100.0), 2),
                "diff_vs_b0_pp": round(float(np.mean(d_pp)), 3),
                "beat_b0%": round(float((d_pp > 0).mean() * 100.0), 1),
            })
    return pd.DataFrame(ex_rows), pd.DataFrame(op_rows)


def main() -> None:
    print("[Step 2] Loading step1_cache, SFC & 5m warehouses...", flush=True)
    s1 = pickle.load(open(lc.OUT_DIR / "step1_cache.pkl", "rb"))
    pools: dict[str, pd.DataFrame] = s1["pools"]
    sfc_idx = lc.load_sfc_index()
    need_c6 = {str(r.code6).zfill(6) for df in pools.values() for r in df.itertuples(index=False)}
    wh = lc.load_5m_warehouses(sfc_idx["open_map"], sfc_idx["close_map"], need_c6=need_c6)

    bars_w2m5 = wh["w2m5"]
    bars_sh = {**bars_w2m5, **wh["sub2"]}
    bars_unb = {**bars_sh, **wh["extra_unb"]}

    eval_plan: list[tuple[str, str, dict, bool]] = [
        ("E1a_1to2_LowOpen_Sc270", "E1a_1to2_LowOpen_Sc270", bars_w2m5, True),
        ("E1b_1to2_LowOpen_All", "E1b_1to2_LowOpen_All", bars_w2m5, True),
        ("E1c_1to2_HighOpen_gt78", "E1c_1to2_HighOpen_gt78", bars_w2m5, True),
        ("E2a_2to3_OutWin_OpLe3_Sc80", "E2a_2to3_OutWin_OpLe3_Sc80", bars_w2m5, True),
        ("E2b_2to3_OutWin_OpLe3_AllSc", "E2b_2to3_OutWin_OpLe3_AllSc", bars_w2m5, True),
        ("E2c_2to3_NearMiss_InWin_Sc80_89", "E2c_2to3_NearMiss_InWin_Sc80_89", bars_w2m5, True),
        ("E2d_2to3_OutWin_All_Sc80", "E2d_2to3_OutWin_All_Sc80", bars_w2m5, True),
        ("E3a_3to4_LowOpen_Sc90", "E3a_3to4_LowOpen_Sc90", bars_w2m5, True),
        ("E3b_3to4_LowOpen_Sc84_89", "E3b_3to4_LowOpen_Sc84_89", bars_w2m5, True),
        ("E3c_3to4_Miss1030_Sc90", "E3c_3to4_Miss1030_Sc90", bars_w2m5, True),
        ("E4a_4to5_LowOpen_Sc114", "E4a_4to5_LowOpen_Sc114", bars_w2m5, True),
        ("E4b_4to5_LowOpen_Sc100_113", "E4b_4to5_LowOpen_Sc100_113", bars_w2m5, True),
        ("E4c_4to5_OutWin_All_Sc114", "E4c_4to5_OutWin_All_Sc114", bars_w2m5, True),
        ("E4d_SHigh_Op2Neg_Sc80", "E4d_SHigh_Op2Neg_Sc80", bars_sh, True),
        ("E4e_SHigh_AllEdge", "E4e_SHigh_AllEdge", bars_sh, True),
        ("E5a_20cm_L1_OutWin_Sc65", "E5a_20cm_L1_OutWin_W2M5", bars_w2m5, True),
        ("E5a_20cm_L1_OutWin_Sc65", "E5a_20cm_L1_OutWin_UNB", bars_unb, True),
        ("E6a_20cm_L4_OutWin_Sc70", "E6a_20cm_L4_OutWin_W2M5", bars_w2m5, True),
        ("E6a_20cm_L4_OutWin_Sc70", "E6a_20cm_L4_OutWin_UNB", bars_unb, True),
        ("E6b_20cm_L2_Edge_Sc65", "E6b_20cm_L2_Edge_W2M5", bars_w2m5, True),
        ("E6b_20cm_L2_Edge_Sc65", "E6b_20cm_L2_Edge_UNB", bars_unb, True),
    ]

    all_metrics, all_trades = [], []
    all_miss_zt, all_miss_dt = {}, {}
    for pk, lbl, b_src, pit_only in eval_plan:
        df_p = pools[pk]
        n_elig = int(df_p["pit_a1_a4_ok"].sum()) if pit_only else len(df_p)
        df_tr, mz, md, n5m = _eval_leg(lbl, df_p, b_src, sfc_idx, pit_only=pit_only)
        rows = _summarize_leg(lbl, n_elig, n5m, df_tr, mz, md, sfc_idx["cal_all"], sfc_idx["hs300_map"])
        all_metrics.extend(rows)
        all_miss_zt[lbl] = {k: dict(v) for k, v in mz.items()}
        all_miss_dt[lbl] = {k: dict(v) for k, v in md.items()}
        if not df_tr.empty:
            all_trades.append(df_tr)
        print(f"  [{lbl:32s}] elig={n_elig:4d}, 5m={n5m:4d}, fills={len(df_tr)//4 if not df_tr.empty else 0:5d}", flush=True)

    mdf = pd.DataFrame(all_metrics)
    tdf_all = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    ex_delta_df, op_delta_df = _calc_paired_exit_and_open_deltas(tdf_all)

    mdf.to_csv(lc.OUT_DIR / "step2_per_leg_rules_metrics.csv", index=False)
    ex_delta_df.to_csv(lc.OUT_DIR / "paired_exit_deltas.csv", index=False)
    op_delta_df.to_csv(lc.OUT_DIR / "paired_vs_open_deltas.csv", index=False)
    pickle.dump({"metrics_df": mdf, "trades_df": tdf_all, "miss_zt": all_miss_zt, "miss_dt": all_miss_dt}, open(lc.OUT_DIR / "step2_results.pkl", "wb"))

    tri_pass = mdf[mdf["tri_split_pass"] & (mdf["entry_rule"] != "B0_0925_OpenDirect")]
    print(f"\n=== TRI-SPLIT PASSERS (non-B0): {len(tri_pass)} ===")
    cols_s = ["leg", "entry_rule", "exit_rule", "ALL_n", "ALL_miss_zt%", "ALL_wr%", "ALL_avg80%", "ALL_vs_open%", "ALL_slot_80x", "ALL_slot_120x", "ALL_stripTop1_80x", "21_23_IS_slot_80x", "24_25_VAL_slot_80x", "26_OOS_slot_80x"]
    if not tri_pass.empty:
        print(tri_pass.sort_values("ALL_slot_80x", ascending=False)[cols_s].to_string(index=False))
    top_all = mdf[mdf["entry_rule"] != "B0_0925_OpenDirect"].sort_values("ALL_slot_80x", ascending=False).head(20)
    print("\n=== TOP 20 CONFIGS ACROSS ALL LEGS (by ALL_slot_80x) ===")
    print(top_all[cols_s].to_string(index=False))


if __name__ == "__main__":
    main()
