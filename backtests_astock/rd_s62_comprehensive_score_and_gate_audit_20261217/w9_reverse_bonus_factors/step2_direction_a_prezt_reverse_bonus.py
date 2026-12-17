#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_direction_a_prezt_reverse_bonus.py — Evaluate all Direction A pre-ZT good-pattern positive bonuses."""
from __future__ import annotations

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

from _w9_common import CACHE_DIR, DECAY_CACHE, OUT_DIR, WINDOWS_5Y, bh_fdr, summarize_trades
from _w9_dir_a_lib import eval_one_dir_a_rule, get_bonus_scales, get_dir_a_rules
from _w9_eval_lib import compute_mtm_single, pick_strategy_slot


def _run_transient_dir_a(tr_df: pd.DataFrame) -> pd.DataFrame:
    rules = get_dir_a_rules()
    rows: list[dict[str, Any]] = []
    for sid, g in tr_df.groupby("sid"):
        r80_all = g["net_ret_080"].to_numpy(float)
        for rid, desc, mfn, _ in rules:
            m = mfn(g)
            r_hit = g.loc[m, "net_ret_080"].to_numpy(float)
            r_miss = g.loc[~m, "net_ret_080"].to_numpy(float)
            sh = summarize_trades(r_hit, cmp_r80=r_miss if len(r_miss) >= 3 else None)
            sm = summarize_trades(r_miss)
            rows.append({
                "sid": sid, "rule_id": rid, "desc": desc, "total_n": len(g),
                "hit_n": sh["n"], "hit_wr120%": sh["wr120%"], "hit_avg80%": sh["avg80%"], "hit_avg120%": sh["avg120%"],
                "hit_ex2_120%": sh["exTop2_avg120%"], "miss_n": sm["n"], "miss_wr120%": sm["wr120%"],
                "miss_avg120%": sm["avg120%"], "pval": sh["pval"],
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    full = pd.read_parquet(CACHE_DIR / "w9_full_pools.parquet")
    tr_df = pd.read_parquet(CACHE_DIR / "w9_transient_pools.parquet")
    meta = pickle.load(open(DECAY_CACHE / "meta_cal.pkl", "rb"))
    cal, c300 = meta["cal_5y"], meta["c300"]

    sids = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]
    rules = get_dir_a_rules()
    rows: list[dict[str, Any]] = []

    for sid in sids:
        df_s = full[full["sid"] == sid].copy().reset_index(drop=True)
        g_ok = df_s["gates_active"].to_numpy(bool)
        score_cols = ["score", "score_oh3"] if sid in ("s_1to2", "s_3to4", "s_20cm_l1_lowopen") else ["score"]

        for sc_col in score_cols:
            pass0 = df_s.loc[g_ok & (df_s[sc_col].to_numpy(float) >= df_s["thr"].to_numpy(float))].copy()
            pk0 = pick_strategy_slot(pass0, sid, use_score_col=sc_col)
            bm0 = compute_mtm_single(pk0, cal, c300, WINDOWS_5Y)
            bkeys0: dict[str, set[tuple[str, str]]] = {}
            for wn, lo, hi in WINDOWS_5Y:
                st = pk0[(pk0["buy_date"] >= lo) & (pk0["buy_date"] <= hi)] if not pk0.empty else pk0
                bkeys0[wn] = {(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in st.itertuples(index=False)} if not st.empty else set()

            scales = get_bonus_scales(sid)
            for rid, desc, mfn, targets in rules:
                if targets is not None and sid not in targets:
                    continue
                mask = mfn(df_s)
                for b in scales:
                    rows.append(eval_one_dir_a_rule(df_s, sid, rid, desc, mask, b, sc_col, bm0, bkeys0, cal, c300, mode="pull_and_rerank"))
                # Also test rerank-only with middle bonus
                rows.append(eval_one_dir_a_rule(df_s, sid, rid, desc, mask, scales[1], sc_col, bm0, bkeys0, cal, c300, mode="rerank_only"))

    out = pd.DataFrame(rows)
    out["bh_fdr_pull_5y"] = bh_fdr(out["pull_5Y_pval"].fillna(1.0).to_numpy(float))
    out.to_csv(OUT_DIR / "w9_dir_a_full_grid.csv", index=False)

    tr_out = _run_transient_dir_a(tr_df)
    tr_out.to_csv(OUT_DIR / "w9_dir_a_transient.csv", index=False)

    print(f"[Step 2 DONE in {time.time()-t0:.1f}s | grid={len(out)} rows | trans={len(tr_out)} rows]", flush=True)
    # Show top promising rows where pulled IS & OOS both positive and N>=3 or slot IS/OOS positive
    sub = out[(out["mode"] == "pull_and_rerank") & (out["pulled_total_n"] >= 3)]
    cand = sub[
        ((sub["pull_IS_21_24_avg120"] > 0) & (sub["pull_OOS_25_26_avg120"] > 0))
        | ((sub["slot_IS_21_24_d_nav120%"] > 0) & (sub["slot_OOS_25_26_d_nav120%"] > 0))
    ].sort_values(["base_type", "slot_5Y_d_nav120%"], ascending=[True, False])
    print("=== Promising Direction A (IS & OOS > 0) ===")
    cols_show = ["base_type", "sid", "rule_id", "bonus", "pull_IS_21_24_n", "pull_IS_21_24_avg120", "pull_OOS_25_26_n", "pull_OOS_25_26_avg120", "pull_5Y_ex2_120", "slot_IS_21_24_d_nav120%", "slot_OOS_25_26_d_nav120%", "slot_5Y_d_nav120%"]
    print(cand[cols_show].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
