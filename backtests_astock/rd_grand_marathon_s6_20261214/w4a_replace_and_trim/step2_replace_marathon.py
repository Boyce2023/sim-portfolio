#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_replace_marathon.py — Wave 4A full strategy replacement & leg evaluation in S5_PLUS."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w4a_lib import (  # noqa: E402
    FEES,
    build_or_load_s5plus_pools,
    eval_scenario,
    load_track1_fast_ctx,
    load_v3_candidates,
    make_slot_rank_fn,
    prep_tier1_rep_df,
    prepare_tier2_candidates,
    run_s5_tier2_forward_mirror,
)


def _split_m2_m3(df: pd.DataFrame, cal_h: list[str], cal_l: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ch, cl = set(cal_h), set(cal_l)
    return df[df["buy_date"].isin(ch)].copy(), df[df["buy_date"].isin(cl)].copy()


def _make_base_res(ctx: dict[str, Any], stk_map: dict[str, Any], v2: pd.DataFrame, v3: pd.DataFrame) -> dict[float, dict[str, dict[str, Any]]]:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    out = {}
    for fb in FEES:
        out[fb] = {
            "r2": run_s5_tier2_forward_mirror(base["assets"], v2, None, stk_map, ctx["rk_h"], cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=fb, ice_3d_map=rp["ice_3d_max"]),
            "r3": run_s5_tier2_forward_mirror(base["assets"], v3, None, stk_map, ctx["rk_l"], cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=fb, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"]),
        }
    return out


def _tag_rows(rows: list[dict[str, Any]], group: str, drop_leg: str, cand: str, mode: str) -> list[dict[str, Any]]:
    for r in rows:
        r["group"] = group
        r["dropped_leg"] = drop_leg
        r["candidate"] = cand
        r["mode"] = mode
    return rows


def run_part_2a_and_2b(ctx: dict[str, Any], pools: dict[str, Any], stk_map: dict[str, Any], v3_raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    v2_plus, v3_plus = pools["05_S5_PLUS_T9b_L2M30"]
    base_res = _make_base_res(ctx, stk_map, v2_plus, v3_plus)
    all_rows: list[dict[str, Any]] = []
    all_rows.extend(_tag_rows(eval_scenario(ctx, stk_map, base_res, v2_plus, v3_plus, None, ctx["rk_h"], ctx["rk_l"], "00_S5_PLUS_BASE", "no_yield", None), "BASE", "NONE", "NONE", "baseline"))

    # Part 2A: Replace s_20cm_l1_lowopen with 6 V3.0 strategies (no_yield vs plan_A vs plan_B; ALL vs GE13T)
    v2_no_l1 = v2_plus[v2_plus["sid"] != "s_20cm_l1_lowopen"].copy()
    v3_no_l1 = v3_plus[v3_plus["sid"] != "s_20cm_l1_lowopen"].copy()
    all_rows.extend(_tag_rows(eval_scenario(ctx, stk_map, base_res, v2_no_l1, v3_no_l1, None, ctx["rk_h"], ctx["rk_l"], "2A_DROP_L1", "no_yield", None), "2A_L1_REPLACE", "s_20cm_l1_lowopen", "NONE", "drop_only"))

    l1_specs = [
        ("AbnCombo_V3", "AbnCombo_V3", None),
        ("Y5_V3", "Y5_V3", None),
        ("Y5_V3_GE13T", "Y5_V3", 1.3),
        ("Y4a_V3", "Y4a_V3", None),
        ("Y4a_V3_GE13T", "Y4a_V3", 1.3),
        ("M5b_V3", "M5b_V3", None),
        ("M5b_V3_GE13T", "M5b_V3", 1.3),
        ("C1_V3", "C1_V3", None),
        ("Duli20cm_V3", "Duli20cm_V3", None),
        ("Duli20cm_V3_GE13T", "Duli20cm_V3", 1.3),
    ]
    for cname, src_k, min_amt in l1_specs:
        t2_df = prepare_tier2_candidates(v3_raw[src_k], cname, prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=min_amt, sub_prio=0.0)
        for ym in ("no_yield", "plan_A", "plan_B"):
            tag = f"2A_L1_{cname}_{ym}"
            rs = eval_scenario(ctx, stk_map, base_res, v2_no_l1, v3_no_l1, t2_df, ctx["rk_h"], ctx["rk_l"], tag, ym, target_sid="tier2_fill")
            all_rows.extend(_tag_rows(rs, "2A_L1_REPLACE", "s_20cm_l1_lowopen", cname, ym))

    # Cross-check key L1 winners on T9a_L2M30 as well
    v2_9a, v3_9a = pools["04_S5_PLUS_T9a_L2M30"]
    base_9a = _make_base_res(ctx, stk_map, v2_9a, v3_9a)
    all_rows.extend(_tag_rows(eval_scenario(ctx, stk_map, base_9a, v2_9a, v3_9a, None, ctx["rk_h"], ctx["rk_l"], "00_S5_PLUS_T9a_BASE", "no_yield", None), "BASE_T9a", "NONE", "NONE", "baseline"))
    v2_9a_nl1, v3_9a_nl1 = v2_9a[v2_9a["sid"] != "s_20cm_l1_lowopen"].copy(), v3_9a[v3_9a["sid"] != "s_20cm_l1_lowopen"].copy()
    for cname, src_k, min_amt in [("AbnCombo_V3", "AbnCombo_V3", None), ("Y5_V3_GE13T", "Y5_V3", 1.3)]:
        t2_df = prepare_tier2_candidates(v3_raw[src_k], cname, prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=min_amt, sub_prio=0.0)
        for ym in ("plan_A", "plan_B"):
            rs = eval_scenario(ctx, stk_map, base_9a, v2_9a_nl1, v3_9a_nl1, t2_df, ctx["rk_h"], ctx["rk_l"], f"T9a_L1_{cname}_{ym}", ym, target_sid="tier2_fill")
            all_rows.extend(_tag_rows(rs, "2A_T9a_CHECK", "s_20cm_l1_lowopen", cname, ym))
    return all_rows, base_res


def run_part_2b(ctx: dict[str, Any], pools: dict[str, Any], stk_map: dict[str, Any], v3_raw: dict[str, pd.DataFrame], base_res: dict[str, Any]) -> list[dict[str, Any]]:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    v2_plus, v3_plus = pools["05_S5_PLUS_T9b_L2M30"]
    rows: list[dict[str, Any]] = []

    core_targets = ["s_20cm_l2_inst", "s_5ban", "s_4to5", "s_fangong", "s_high"]
    strong_cands = [
        ("AbnCombo_V3", "AbnCombo_V3", None),
        ("Y5_V3", "Y5_V3", None),
        ("Y5_V3_GE13T", "Y5_V3", 1.3),
        ("Y4a_V3", "Y4a_V3", None),
        ("M5b_V3", "M5b_V3", None),
    ]
    for tgt in core_targets:
        v2_drop = v2_plus[v2_plus["sid"] != tgt].copy()
        v3_drop = v3_plus[v3_plus["sid"] != tgt].copy()
        rows.extend(_tag_rows(eval_scenario(ctx, stk_map, base_res, v2_drop, v3_drop, None, ctx["rk_h"], ctx["rk_l"], f"2B_{tgt}_DROP", "no_yield", None), "2B_CORE_REPLACE", tgt, "NONE", "drop_only"))

        for cname, src_k, min_amt in strong_cands:
            # 1) Direct slot priority replacement (Tier-1 at tgt's exact rank, no_yield)
            rep_sid = f"rep_{cname}"
            rep_df = prep_tier1_rep_df(v3_raw[src_k], rep_sid, prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=min_amt)
            rep_m2, rep_m3 = _split_m2_m3(rep_df, cache["cal_h"], cache["cal_l"])
            v2_slot = pd.concat([v2_drop, rep_m2], ignore_index=True)
            v3_slot = pd.concat([v3_drop, rep_m3], ignore_index=True)
            rk2_s = make_slot_rank_fn(ctx["rk_h"], tgt, rep_sid)
            rk3_s = make_slot_rank_fn(ctx["rk_l"], tgt, rep_sid)
            rs_slot = eval_scenario(ctx, stk_map, base_res, v2_slot, v3_slot, None, rk2_s, rk3_s, f"2B_{tgt}_{cname}_atSlot", "no_yield", target_sid=rep_sid)
            rows.extend(_tag_rows(rs_slot, "2B_CORE_REPLACE", tgt, cname, "at_slot_no_yield"))

            # 2) Tier-2 09:25 unconditional yield (plan_A & plan_B) after dropping tgt
            t2_df = prepare_tier2_candidates(v3_raw[src_k], cname, prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=min_amt, sub_prio=0.0)
            for ym in ("plan_A", "plan_B"):
                rs_t2 = eval_scenario(ctx, stk_map, base_res, v2_drop, v3_drop, t2_df, ctx["rk_h"], ctx["rk_l"], f"2B_{tgt}_{cname}_{ym}", ym, target_sid="tier2_fill")
                rows.extend(_tag_rows(rs_t2, "2B_CORE_REPLACE", tgt, cname, f"tier2_{ym}"))
    return rows


def run_remaining_pillars_loso(ctx: dict[str, Any], pools: dict[str, Any], stk_map: dict[str, Any], base_res: dict[float, Any]) -> list[dict[str, Any]]:
    v2_plus, v3_plus = pools["05_S5_PLUS_T9b_L2M30"]
    rows: list[dict[str, Any]] = []
    for tgt in ("s_1to2", "s_2to3", "s_3to4", "s_20cm_l4_v11"):
        v2_d = v2_plus[v2_plus["sid"] != tgt].copy()
        v3_d = v3_plus[v3_plus["sid"] != tgt].copy()
        rows.extend(_tag_rows(eval_scenario(ctx, stk_map, base_res, v2_d, v3_d, None, ctx["rk_h"], ctx["rk_l"], f"LOSO_{tgt}_DROP", "no_yield", None), "LOSO_PILLAR", tgt, "NONE", "drop_only"))
    return rows


def build_leg_taken_stats(base_res: dict[float, Any]) -> pd.DataFrame:
    """Compute per-leg taken stats in S5_PLUS at 80bps & 120bps."""
    rows = []
    for fb in (80.0, 120.0):
        for ep, r in [("M2", base_res[fb]["r2"]), ("M3", base_res[fb]["r3"]), ("P3_2026_OOS", base_res[fb]["r3"])]:
            tdf = r["tdf"]
            if ep == "P3_2026_OOS":
                tdf = tdf[tdf["buy_date"] >= "2026-01-01"]
            for sid, g in tdf.groupby("sid"):
                rets = g["net_ret"].to_numpy(float)
                ex1 = float(np.delete(rets, int(np.argmax(rets))).mean() * 100.0) if (len(rets) > 1 and np.max(rets) > 0) else (float(rets.mean() * 100.0) if len(rets) else 0.0)
                rows.append({
                    "fee_bps": int(fb), "period": ep, "sid": str(sid),
                    "n": int(len(rets)), "wr%": round(float((rets > 0).mean() * 100.0), 1),
                    "avg%": round(float(rets.mean() * 100.0), 2), "exTop1_avg%": round(ex1, 2),
                    "chain_mult": round(float(np.prod(1.0 + rets)), 4),
                })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    ctx = load_track1_fast_ctx()
    pools, stk_map = build_or_load_s5plus_pools(ctx)
    v3_raw = load_v3_candidates()

    rows_a, base_res = run_part_2a_and_2b(ctx, pools, stk_map, v3_raw)
    rows_b = run_part_2b(ctx, pools, stk_map, v3_raw, base_res)
    rows_p = run_remaining_pillars_loso(ctx, pools, stk_map, base_res)
    df = pd.DataFrame(rows_a + rows_b + rows_p)
    df.to_csv(CUR / "w4a_replace_matrix.csv", index=False)

    leg_df = build_leg_taken_stats(base_res)
    leg_df.to_csv(CUR / "w4a_main10_taken_stats.csv", index=False)

    # Print quick summary at 120bps and 80bps for M2 / M3 / P3_2026_OOS / P1a
    for fb in (80, 120):
        print(f"\n=== PART 2A: L1 REPLACEMENT SUMMARY ({fb}bps, S5_PLUS_T9b_L2M30) ===")
        s = df[(df["group"].isin(["BASE", "2A_L1_REPLACE"])) & (df["fee_bps"] == fb)]
        for tag, g in s.groupby("tag", sort=False):
            gm = g.set_index("period")
            print(f"  {tag:34s} | M2={gm.loc['M2','nav']:9.2f}x (stC={gm.loc['M2','stripCasc_nav']:9.2f}x c={int(gm.loc['M2','casc_n'])}) P1a={gm.loc['P1a','nav']:8.2f}x | M3={gm.loc['M3','nav']:9.2f}x (stC={gm.loc['M3','stripCasc_nav']:9.2f}x c={int(gm.loc['M3','casc_n'])}) 26OOS={gm.loc['P3_2026_OOS','nav']:6.2f}x | inj={int(gm.loc['M3','inj_n'])}(wr={gm.loc['M3','inj_wr%']:.1f}%,y={int(gm.loc['M3','yield_n'])}) ex1={gm.loc['M3','inj_nav_exTop1']:8.2f}x MDD={gm.loc['M3','mdd%']:.2f}%")
    print(f"\n[STEP 2 DONE in {time.time()-t0:.1f}s] rows={len(df)}")


if __name__ == "__main__":
    main()
