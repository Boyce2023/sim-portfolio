#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_per_leg_node_audit.py — Evaluate all 8 5m nodes x 3 paired exits per leg independently."""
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

import _w2a5m_common as wc  # noqa: E402


def _eval_leg_nodes(
    leg_name: str,
    df_leg: pd.DataFrame,
    bars_src: dict[tuple[str, str], np.ndarray],
    sfc_idx: dict[str, Any],
    pit_only: bool = True,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]], int]:
    """Scan all 8 causal 5m rules on a single isolated leg and simulate paired X1/X2/X3."""
    sub = df_leg[df_leg["pit_a1_a4_ok"].astype(bool)].copy() if pit_only else df_leg.copy()
    stk_map = sfc_idx["stk"]
    miss_by_rule: dict[str, dict[str, int]] = {nr: defaultdict(int) for nr in wc.NODE_RULES}
    trade_rows: list[dict[str, Any]] = []
    n_with_5m = 0

    for r in sub.itertuples(index=False):
        c6, bd = str(r.code6).zfill(6), str(r.buy_date)[:10]
        arr = bars_src.get((c6, bd))
        if arr is None or c6 not in stk_map:
            continue
        n_with_5m += 1
        hits = wc.eval_3nodes_causal(arr, float(r.pre_close), float(r.open_px), bool(r.is_20cm))
        for nr, info in hits.items():
            if info["status"] == "MISS_ZT":
                miss_by_rule[nr][bd] += 1
                continue
            ex_map = wc.sim_paired_exits(stk_map[c6], bd, float(info["buy_px"]))
            if ex_map is None:
                continue
            for xr, ex in ex_map.items():
                trade_rows.append({
                    "leg": leg_name, "node_rule": nr, "exit_rule": xr,
                    "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
                    "score": float(r.score), "open_pct": float(r.open_pct), "is_20cm": bool(r.is_20cm),
                    "pit_a1_a4_ok": bool(r.pit_a1_a4_ok),
                    "sig_hhmm": int(info["sig_hhmm"]), "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]),
                    "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]),
                    "dt_carry": bool(ex["dt_carry"]), "t0_zt": bool(ex["t0_zt"]),
                    "net_ret_080": float(ex["net_ret_080"]), "net_ret_120": float(ex["net_ret_120"]),
                    "mtm_080": ex["mtm_080"], "mtm_120": ex["mtm_120"],
                })
    return pd.DataFrame(trade_rows), miss_by_rule, n_with_5m


def _summarize_leg_metrics(
    leg_lbl: str, n_pool: int, n_5m: int, df_tr: pd.DataFrame,
    miss_by_rule: dict[str, dict[str, int]], cal_all: list[str], hs300_map: dict[str, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_splits = wc.SPLITS_A + [s for s in wc.SPLITS_B if s[0] != "26_OOS"] + [("ALL", "2021-01-01", "2026-12-10")]
    for nr in wc.NODE_RULES:
        sub_n = df_tr[df_tr["node_rule"] == nr] if not df_tr.empty else pd.DataFrame()
        ms = miss_by_rule[nr]
        for xr in wc.EXIT_RULES:
            sub_x = sub_n[sub_n["exit_rule"] == xr] if not sub_n.empty else pd.DataFrame()
            rec: dict[str, Any] = {"leg": leg_lbl, "node_rule": nr, "exit_rule": xr, "pool_n": n_pool, "cov_5m_n": n_5m}
            for sp_lbl, lo, hi in all_splits:
                m = wc.calc_d15_split_metrics(sub_x, ms, cal_all, hs300_map, lo, hi)
                for k, v in m.items():
                    rec[f"{sp_lbl}_{k}"] = v
            rows.append(rec)
    return rows


def main() -> None:
    print("[Step 2] Loading pools_cache, SFC & 5m bars...", flush=True)
    pc = pickle.load(open(wc.OUT_DIR / "pools_cache.pkl", "rb"))
    pools: dict[str, pd.DataFrame] = pc["pools"]
    raw = wc.load_sfc_and_bench()
    sfc_idx = wc.build_sfc_index(raw)
    need_c6 = {str(r.code6).zfill(6) for df in pools.values() for r in df.itertuples(index=False)}
    store = wc.load_5m_store(sfc_idx["open_map"], need_c6=need_c6)
    bars_main = store["main"]
    bars_sh_all = {**bars_main, **store["sub2"]}
    bars_20_all = {**bars_main, **store["p20"]}

    all_metrics: list[dict[str, Any]] = []
    all_trades: list[pd.DataFrame] = []
    all_misses: dict[str, dict[str, dict[str, int]]] = {}

    eval_plan: list[tuple[str, str, dict, bool]] = [
        ("L1_s3to4_low_sc90", "L1_s3to4_low_sc90", bars_main, True),
        ("L1b_s3to4_low_sc84_89", "L1b_s3to4_low_sc84_89", bars_main, True),
        ("L1c_s3to4_miss1030", "L1c_s3to4_miss1030", bars_main, True),
        ("L2a_shigh_op2neg_sc80", "L2a_shigh_op2neg_MAIN", bars_main, True),
        ("L2a_shigh_op2neg_sc80", "L2a_shigh_op2neg_SUB2_100", bars_sh_all, True),
        ("L2b_shigh_op2neg_untrig", "L2b_shigh_untrig_SUB2_100", bars_sh_all, True),
        ("L2c_shigh_outband", "L2c_shigh_outband_SUB2", bars_sh_all, True),
        ("L3_s4to5_out_sc114", "L3_s4to5_out_sc114", bars_main, True),
        ("L4_s2to3_out_sc80", "L4_s2to3_out_TF_ONLY", bars_main, True),
        ("L5a_s1to2_lowopen_all", "L5a_s1to2_lowopen_PARTIAL", bars_main, True),
        ("L5b_s1to2_lowopen_sc270", "L5b_s1to2_sc270_PARTIAL", bars_main, True),
        ("L6_20cm_L4_hiopen_sc70", "L6_20cm_L4_PARTIAL_P20", bars_20_all, True),
        ("L7a_20cm_L1_hiopen_sc70", "L7a_20cm_L1_sc70_PARTIAL_P20", bars_20_all, True),
        ("L7b_20cm_L1_hiopen_sc60", "L7b_20cm_L1_sc60_PARTIAL_P20", bars_20_all, True),
        ("L1_s3to4_low_sc90", "L1_s3to4_low_sc90_NO_A4", bars_main, False),
    ]

    for pool_key, lbl, b_src, pit_only in eval_plan:
        df_p = pools[pool_key]
        n_elig = int(df_p["pit_a1_a4_ok"].sum()) if pit_only else len(df_p)
        df_tr, ms, n5m = _eval_leg_nodes(lbl, df_p, b_src, sfc_idx, pit_only=pit_only)
        rows = _summarize_leg_metrics(lbl, n_elig, n5m, df_tr, ms, sfc_idx["cal_all"], sfc_idx["hs300_map"])
        all_metrics.extend(rows)
        all_misses[lbl] = {k: dict(v) for k, v in ms.items()}
        if not df_tr.empty:
            all_trades.append(df_tr)
        print(f"  [{lbl}] elig={n_elig}, 5m={n5m}, fills={len(df_tr)//3 if not df_tr.empty else 0}", flush=True)

    mdf = pd.DataFrame(all_metrics)
    mdf.to_csv(wc.OUT_DIR / "step2_per_leg_node_metrics.csv", index=False)
    tdf_all = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    pickle.dump({"metrics_df": mdf, "trades_df": tdf_all, "misses": all_misses}, open(wc.OUT_DIR / "step2_results.pkl", "wb"))

    # Print crisp X1 vs X2 vs X3 summary on Gate-0 passing & key partial legs
    print("\n=== STEP 2 TOP HIGHLIGHTS (X1 vs X2 vs X3 on L1_s3to4_low_sc90 & L2a_shigh_SUB2_100) ===")
    for leg_show in ("L1_s3to4_low_sc90", "L1b_s3to4_low_sc84_89", "L1c_s3to4_miss1030", "L2a_shigh_op2neg_SUB2_100", "L3_s4to5_out_sc114"):
        sub = mdf[mdf["leg"] == leg_show]
        if sub.empty:
            continue
        cols = ["node_rule", "exit_rule", "ALL_n", "ALL_miss_zt%", "ALL_wr%", "ALL_avg80%", "ALL_dew_80x", "ALL_slot_80x", "ALL_mdd80%", "21_23_IS_n", "21_23_IS_wr%", "21_23_IS_dew_80x", "24_25_VAL_n", "24_25_VAL_wr%", "24_25_VAL_dew_80x", "26_OOS_n", "26_OOS_wr%", "26_OOS_dew_80x"]
        print(f"\n--- {leg_show} ---")
        print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
