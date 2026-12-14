#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_task1_standalone.py — Task 1: Rolling PIT TGB Standalone Strategy Grid (Long + Dense Windows)."""
from __future__ import annotations

import os
import pickle
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _t3_lib import OUT_DIR, attach_tgb_exec_cols, build_candidate_pool, eval_standalone_window, load_tgb_and_market

LONG_LO, LONG_HI = "2025-12-16", "2026-12-11"
DENSE_LO, DENSE_HI = "2026-10-19", "2026-12-11"


def build_specs(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, pd.Series], list[tuple[str, str, str]]]:
    """Define Signal cores, Entry/Board filters, and ~98 principled Grid combinations."""
    rk_s = (["strict_net_score", "rel_net_score", "raw_n_bull", "t1_amt_yi"], [False, False, False, False])
    rk_r = (["rel_net_score", "strict_net_score", "raw_n_bull", "t1_amt_yi"], [False, False, False, False])
    rk_u = (["raw_n_bull", "raw_n_bull_cm", "raw_net_bull", "t1_amt_yi"], [False, False, False, False])
    rk_d = (["strict_avoid_d", "raw_n_bear", "strict_net_score", "t1_amt_yi"], [False, False, False, False])

    sigs: dict[str, tuple[pd.Series, list[str], list[bool]]] = {
        "S1_strict_S": (df["strict_grade"] == "S", *rk_s),
        "S2_strict_SA": (df["strict_grade"].isin(["S", "A"]), *rk_s),
        "S3_strict_SAB": (df["strict_grade"].isin(["S", "A", "B"]), *rk_s),
        "S4a_rel_08": (df["rel_net_score"] >= 0.8, *rk_r),
        "S4b_rel_12": (df["rel_net_score"] >= 1.2, *rk_r),
        "S5_raw_bull2": (df["raw_n_bull"] >= 2, *rk_u),
        "S6_raw_bull3": (df["raw_n_bull"] >= 3, *rk_u),
        "S7_raw_bull_cm2": (df["raw_n_bull_cm"] >= 2, *rk_u),
        "S8a_SAB_thMain": (df["strict_grade"].isin(["S", "A", "B"]) & (df["stock_th_main"] == 1), *rk_s),
        "S8b_raw2_thNet2": ((df["raw_n_bull"] >= 2) & (df["stock_th_raw_net"] >= 2), *rk_u),
        "S9a_d_anti_bear1": ((df["strict_avoid_d"] >= 1) & (df["strict_avoid_pts"] == 0), *rk_d),
        "S9b_d_anti_bear2": ((df["strict_avoid_d"] >= 2) & (df["strict_avoid_pts"] == 0), *rk_d),
        "S10a_SA_reg0": (df["strict_grade"].isin(["S", "A"]) & (df["mkt_strict_regime_net"] >= 0), *rk_s),
        "S10b_SAB_reg0": (df["strict_grade"].isin(["S", "A", "B"]) & (df["mkt_strict_regime_net"] >= 0), *rk_s),
        "S10c_raw2_regAtt": ((df["raw_n_bull"] >= 2) & (df["mkt_raw_att"] >= df["mkt_raw_dfn"]), *rk_u),
    }

    base_ok = df["buyable"] & (~df["unbuy_dt"]) & (~df["is_st"]) & (df["k_idx"] >= 0)
    entries: dict[str, pd.Series] = {
        "E0_open_all": base_ok,
        "E1_open_mild": base_ok & df["op_ret%"].between(-3.0, 5.0),
        "E2_open_strong": base_ok & df["op_ret%"].between(1.0, 7.0),
        "E3_prior_zt": base_ok & df["t1_is_zt"],
        "E4_non_zt_dip": base_ok & (~df["t1_is_zt"]) & (df["op_ret%"] <= 3.0),
        "E5_10cm_only": base_ok & df["is_10cm"],
        "E6_20cm_only": base_ok & df["is_20cm"],
        "E0_on_5m_cov": base_ok & df["has_5m"],
        "E7_5m_vwap_hold": base_ok & df["e7_ok"],
        "E8_5m_dip_buy": (~df["is_st"]) & (df["k_idx"] >= 0) & df["e8_ok"],
    }

    combos: list[tuple[str, str, str]] = []
    for s in ("S1_strict_S", "S2_strict_SA", "S3_strict_SAB", "S4a_rel_08", "S5_raw_bull2", "S6_raw_bull3", "S7_raw_bull_cm2"):
        for e in ("E0_open_all", "E1_open_mild", "E2_open_strong", "E3_prior_zt", "E4_non_zt_dip", "E5_10cm_only", "E6_20cm_only"):
            combos.append((s, e, "X1_T1_close"))
    for s in ("S4b_rel_12", "S8a_SAB_thMain", "S8b_raw2_thNet2", "S9a_d_anti_bear1", "S9b_d_anti_bear2", "S10a_SA_reg0", "S10b_SAB_reg0", "S10c_raw2_regAtt"):
        for e in ("E0_open_all", "E1_open_mild", "E2_open_strong"):
            combos.append((s, e, "X1_T1_close"))
    combos.extend([("S8b_raw2_thNet2", "E3_prior_zt", "X1_T1_close"), ("S8b_raw2_thNet2", "E4_non_zt_dip", "X1_T1_close"),
                   ("S10b_SAB_reg0", "E3_prior_zt", "X1_T1_close"), ("S10b_SAB_reg0", "E4_non_zt_dip", "X1_T1_close")])
    for s in ("S2_strict_SA", "S3_strict_SAB", "S4a_rel_08", "S5_raw_bull2", "S6_raw_bull3", "S7_raw_bull_cm2", "S8b_raw2_thNet2", "S10b_SAB_reg0"):
        for ex in ("X2_Simple2", "X3_T2_or_ZT"):
            combos.append((s, "E0_open_all", ex))
    for s in ("S2_strict_SA", "S3_strict_SAB", "S5_raw_bull2", "S6_raw_bull3"):
        for ex in ("X2_Simple2", "X3_T2_or_ZT"):
            combos.append((s, "E1_open_mild", ex))
    for s in ("S2_strict_SA", "S3_strict_SAB", "S5_raw_bull2", "S6_raw_bull3"):
        for e in ("E0_on_5m_cov", "E7_5m_vwap_hold", "E8_5m_dip_buy"):
            combos.append((s, e, "X1_T1_close"))
    return sigs, entries, combos


def main() -> None:
    t0 = time.time()
    data = load_tgb_and_market()
    df = attach_tgb_exec_cols(data["st"], data["px_by_c"], data["m5_map"])
    cal, c300_px, px_by_c = data["cal"], data["c300_px"], data["px_by_c"]
    sigs, entries, combos = build_specs(df)
    print(f"[Task 1] Loaded TGB={len(df):,} rows; sweeping {len(combos)} variants...", flush=True)

    rows, pool_cache, taken_cache = [], {}, {}
    for sig_nm, ent_nm, ex_nm in combos:
        sig_m, rk_cols, rk_asc = sigs[sig_nm]
        ent_m = entries[ent_nm]
        sub = df[sig_m & ent_m].copy()
        sub_sig_l = df[sig_m & (df["buy_date"] >= LONG_LO) & (df["buy_date"] <= LONG_HI)]
        sub_sig_d = df[sig_m & (df["buy_date"] >= DENSE_LO) & (df["buy_date"] <= DENSE_HI)]
        cov_l = round(float(sub_sig_l["has_5m"].mean() * 100.0), 1) if len(sub_sig_l) else 0.0
        cov_d = round(float(sub_sig_d["has_5m"].mean() * 100.0), 1) if len(sub_sig_d) else 0.0

        pool = build_candidate_pool(sub, px_by_c, ent_nm, ex_nm, rk_cols, rk_asc)
        m_l, tk_l = eval_standalone_window(pool, cal, c300_px, LONG_LO, LONG_HI)
        m_d, tk_d = eval_standalone_window(pool, cal, c300_px, DENSE_LO, DENSE_HI)

        tag = f"{sig_nm}__{ent_nm}__{ex_nm}"
        pool_cache[tag] = pool
        taken_cache[tag] = tk_l
        rows.append({
            "tag": tag, "signal": sig_nm, "entry": ent_nm, "exit": ex_nm,
            "weighted_type": "Unweighted" if sig_nm.startswith(("S5", "S6", "S7", "S8b", "S10c")) else ("AntiBear" if sig_nm.startswith("S9") else "Weighted"),
            "pool_n_long": int((pool["buy_date"] >= LONG_LO).sum()) if not pool.empty else 0,
            "pool_n_dense": int((pool["buy_date"] >= DENSE_LO).sum()) if not pool.empty else 0,
            "cov_5m_long%": cov_l, "cov_5m_dense%": cov_d,
            **{f"long_{k}": v for k, v in m_l.items()},
            **{f"dense_{k}": v for k, v in m_d.items()},
        })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "standalone_tgb_grid.csv", index=False)

    # Top 5 standalone candidates by long_stTop1_80x (requiring n_trades >= 10) for manual audit
    cand5 = res_df[(res_df["long_n_trades"] >= 10) & (~res_df["entry"].isin(["E0_on_5m_cov"]))].sort_values(
        ["long_stTop1_80x", "long_nav_80x"], ascending=[False, False]
    ).head(5)["tag"].tolist()
    top_trades = []
    for tg in cand5:
        tks = sorted(taken_cache[tg], key=lambda x: x["net_ret_80"], reverse=True)[:5]
        for rk_i, tr in enumerate(tks, 1):
            top_trades.append({
                "tag": tg, "rank": rk_i, "buy_date": tr["buy_date"], "exit_date": tr["exit_date"],
                "code6": tr["code6"], "stock_name": tr["stock_name"], "strict_grade": tr["strict_grade"],
                "strict_net_score": tr["strict_net_score"], "raw_n_bull": tr["raw_n_bull"],
                "op_ret%": tr["op_ret%"], "net_ret_80%": round(tr["net_ret_80"] * 100.0, 2),
                "net_ret_120%": round(tr["net_ret_120"] * 100.0, 2),
            })
    pd.DataFrame(top_trades).to_csv(OUT_DIR / "standalone_top5_trades.csv", index=False)

    # Save top candidate pools (Long + Dense + Weighted/Unweighted top) for Task 2 empty-slot filler
    non5m = res_df[~res_df["entry"].isin(["E0_on_5m_cov"])]
    top_l = non5m[non5m["long_n_trades"] >= 5].sort_values(["long_stTop1_80x", "long_nav_80x"], ascending=[False, False]).head(12)["tag"].tolist()
    top_d = non5m[non5m["dense_n_trades"] >= 5].sort_values(["dense_stTop1_80x", "dense_nav_80x"], ascending=[False, False]).head(6)["tag"].tolist()
    top_w = non5m[(non5m["weighted_type"] == "Weighted") & (non5m["long_n_trades"] >= 5)].sort_values("long_stTop1_80x", ascending=False).head(4)["tag"].tolist()
    top20 = list(dict.fromkeys(top_l + top_d + top_w))[:18]
    with open(OUT_DIR / "_standalone_top_pools.pkl", "wb") as fh:
        pickle.dump({tg: pool_cache[tg] for tg in top20}, fh)

    cols_s = ["tag", "long_n_trades", "long_wr%", "long_pl_ratio", "long_dew%", "long_nav_80x", "long_nav_120x", "long_stTop1_80x", "long_stTop2_80x", "long_mdd%", "long_excess_vs_300_pp",
              "dense_n_trades", "dense_wr%", "dense_nav_80x", "dense_stTop1_80x"]
    print(f"[Task 1 DONE in {time.time()-t0:.1f}s] variants={len(res_df)}", flush=True)
    print("\n=== TOP 15 BY LONG_STTOP1_80X ===", flush=True)
    print(res_df.sort_values("long_stTop1_80x", ascending=False).head(15)[cols_s].to_string(index=False), flush=True)
    print("\n=== TOP 10 BY DENSE_STTOP1_80X ===", flush=True)
    print(res_df[res_df["dense_n_trades"] >= 5].sort_values("dense_stTop1_80x", ascending=False).head(10)[cols_s].to_string(index=False), flush=True)
    print("\n=== TOP-5 TRADES OF TOP-5 CANDIDATES ===", flush=True)
    print(pd.DataFrame(top_trades).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
