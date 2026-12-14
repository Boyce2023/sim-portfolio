#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_plateau.py — Smooth neighborhood turnover threshold plateau scan for Tier-2 fillers."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _w4c_common as wc  # noqa: E402

for _p in (wc.W3_DIR, wc.TRACK4):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from s5_tier2_uncond_yield_engine import (  # noqa: E402
    eval_tier2_config,
    prepare_tier2_candidates,
    run_s5_tier2_forward_mirror,
)


def _attach_amt_t1(t2_df: pd.DataFrame, prev_all: dict[str, str], mkt_amt_t: dict[str, float]) -> pd.DataFrame:
    if t2_df.empty:
        return t2_df
    d = t2_df.copy()
    d["amt_t1"] = [float(mkt_amt_t.get(prev_all.get(str(bd)[:10], ""), np.nan)) for bd in d["buy_date"]]
    return d


def _slice_amt(df: pd.DataFrame, lo: float | None, hi: float | None) -> pd.DataFrame:
    if df.empty:
        return df
    m = np.isfinite(df["amt_t1"].to_numpy(float))
    if lo is not None:
        m = m & (df["amt_t1"].to_numpy(float) >= float(lo))
    if hi is not None:
        m = m & (df["amt_t1"].to_numpy(float) < float(hi))
    return df.loc[m].copy().reset_index(drop=True)


def _run_base(ctx: dict[str, Any], stk_map: dict[str, Any]) -> dict[float, dict[str, Any]]:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    out: dict[float, dict[str, Any]] = {}
    for fb in (120.0, 150.0):
        out[fb] = {
            "r2": run_s5_tier2_forward_mirror(
                base["assets"], cache["v2_p13"], None, stk_map, ctx["rk_h"], cache["cal_h"],
                prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A",
                ice_3d_map=rp["ice_3d_max"],
            ),
            "r3": run_s5_tier2_forward_mirror(
                base["assets"], cache["v3_clean"], None, stk_map, ctx["rk_l"], cache["cal_l"],
                prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A",
                zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False,
                mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
            ),
        }
    return out


def main() -> None:
    t0 = time.time()
    ctx = load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    mc = pickle.load(open(wc.CACHE_DIR / "w4c_master_cache.pkl", "rb"))
    stk_map = mc["stk_map"]

    ctx_plus = {
        **ctx,
        "cache": {**cache, "v2_p13": mc["v2_l2m30"], "v3_clean": mc["v3_l2m30"]},
    }
    base_res = _run_base(ctx, stk_map)
    base_res_plus = _run_base(ctx_plus, stk_map)

    b120_m2 = float(np.prod(1.0 + base_res[120.0]["r2"]["dr"]))
    b120_m3 = float(np.prod(1.0 + base_res[120.0]["r3"]["dr"]))
    idx_p1a = [i for i, d in enumerate(base_res[120.0]["r2"]["cal"]) if "2021-11-16" <= str(d) <= "2024-09-23"]
    b120_p1a = float(np.prod(1.0 + base_res[120.0]["r2"]["dr"][idx_p1a]))
    bp120_m2 = float(np.prod(1.0 + base_res_plus[120.0]["r2"]["dr"]))
    bp120_m3 = float(np.prod(1.0 + base_res_plus[120.0]["r3"]["dr"]))
    bp120_p1a = float(np.prod(1.0 + base_res_plus[120.0]["r2"]["dr"][idx_p1a]))

    abn_t2 = _attach_amt_t1(prepare_tier2_candidates(mc["v3_nosw"]["AbnCombo_V3_NoSw"], "AbnCombo_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], None, 0.0), prev_all, rp["mkt_amt_t"])
    y5_t2 = _attach_amt_t1(prepare_tier2_candidates(mc["v3_canon"]["Y5"], "Y5_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], None, 0.1), prev_all, rp["mkt_amt_t"])
    c1_t2 = _attach_amt_t1(prepare_tier2_candidates(mc["v3_nosw"]["C1_V3_DT10_NoSw"], "C1_V3_DT10", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], None, 0.2), prev_all, rp["mkt_amt_t"])

    lo_grid = [0.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    hi_grid: list[float | None] = [None, 2.2, 2.5]

    jobs: list[tuple[str, str, float, float | None, pd.DataFrame | None, str, dict[str, Any], dict[float, Any], float, float, float]] = []
    # Baseline rows
    jobs.append(("00_BASE", "S5_Base", 0.0, None, None, "plan_A", ctx, base_res, b120_p1a, b120_m2, b120_m3))
    jobs.append(("00_BASE", "S5_Plus_L2M30", 0.0, None, None, "plan_A", ctx_plus, base_res_plus, bp120_p1a, bp120_m2, bp120_m3))

    for sname, df_src in [("AbnCombo_V3", abn_t2), ("Y5_V3", y5_t2), ("C1_V3_DT10", c1_t2)]:
        for lo in lo_grid:
            for hi in hi_grid:
                sub = _slice_amt(df_src, lo, hi)
                for ym in ("plan_A", "plan_B"):
                    jobs.append((sname, "S5_Base", lo, hi, sub, ym, ctx, base_res, b120_p1a, b120_m2, b120_m3))

    # AbnCombo + Y5 (same threshold) and Abn(>=1.3T) + Y5(vary)
    for lo in lo_grid:
        for hi in hi_grid:
            sub_same = pd.concat([_slice_amt(abn_t2, lo, hi), _slice_amt(y5_t2, lo, hi)], ignore_index=True)
            for ym in ("plan_A", "plan_B"):
                jobs.append(("Abn_plus_Y5_Same", "S5_Base", lo, hi, sub_same, ym, ctx, base_res, b120_p1a, b120_m2, b120_m3))
            sub_abn13 = pd.concat([_slice_amt(abn_t2, 1.3, None), _slice_amt(y5_t2, lo, hi)], ignore_index=True)
            jobs.append(("Abn13_plus_Y5_Vary", "S5_Base", lo, hi, sub_abn13, "plan_A", ctx, base_res, b120_p1a, b120_m2, b120_m3))

    # AbnCombo on S5_Plus_L2M30 (unbounded + <2.2T + <2.5T)
    for lo in lo_grid:
        for hi in hi_grid:
            sub = _slice_amt(abn_t2, lo, hi)
            for ym in ("plan_A", "plan_B"):
                jobs.append(("AbnCombo_V3", "S5_Plus_L2M30", lo, hi, sub, ym, ctx_plus, base_res_plus, bp120_p1a, bp120_m2, bp120_m3))

    rows = []
    for sname, base_tag, lo, hi, t2_df, ym, c_use, b_use, bp1a, bm2, bm3 in jobs:
        hi_lbl = "None" if hi is None else f"{hi:.1f}T"
        tag = f"{sname}_{base_tag}_GE{lo:.1f}T_LT{hi_lbl}_{ym}"
        res = eval_tier2_config(c_use, b_use, t2_df, stk_map, tag, yield_mode=ym, fee_list=(120.0, 150.0), preempt_bps=30.0)
        f120, f150 = res["by_fee"][120], res["by_fee"][150]
        rows.append({
            "strategy": sname, "main_base": base_tag, "min_amt_T": lo, "max_amt_T": hi_lbl, "yield_mode": ym, "tag": tag,
            "P1a_n_t2": f120["P1a"]["n_t2"], "P1a_120x": f120["P1a"]["nav"],
            "P1a_dmg%": round((f120["P1a"]["nav"] / bp1a - 1.0) * 100.0, 2),
            "M2_n_t2": f120["M2"]["n_t2"], "M2_120x": f120["M2"]["nav"],
            "M2_lift%": round((f120["M2"]["nav"] / bm2 - 1.0) * 100.0, 2),
            "M2_drop": f120["drop_s5_M2"], "M2_casc": f120["casc_s5_M2"], "M2_mdd120": f120["M2"]["mdd%"],
            "P2_2025_120x": f120["P2_2025"]["nav"], "P3_2026_120x": f120["P3_2026"]["nav"], "H2_26_120x": f120["26H2"]["nav"],
            "M3_n_t2": f120["M3"]["n_t2"], "M3_t2_wr%": f120["M3"]["t2_wr%"], "M3_y_n": f120["M3"]["t2_yield_n"],
            "M3_drop": f120["drop_s5_M3"], "M3_casc": f120["casc_s5_M3"], "M3_blk": f120["blk_M3"],
            "M3_120x": f120["M3"]["nav"], "M3_lift120%": round((f120["M3"]["nav"] / bm3 - 1.0) * 100.0, 2),
            "M3_ex300_120x": f120["M3"]["ex300_x"],
            "M3_ex1_120x": f120["M3"]["nav_exTop1"], "M3_ex3_120x": f120["M3"]["nav_exTop3"],
            "M3_mdd120": f120["M3"]["mdd%"], "M3_150x": f150["M3"]["nav"], "M3_mdd150": f150["M3"]["mdd%"],
        })

    out = pd.DataFrame(rows)
    out.to_csv(wc.OUT_DIR / "w4c_switch_plateau.csv", index=False)
    print(f"[STEP2 PLATEAU DONE in {time.time()-t0:.1f}s] rows={len(out)}")
    sub = out[(out["strategy"] == "AbnCombo_V3") & (out["main_base"] == "S5_Base") & (out["max_amt_T"] == "None") & (out["yield_mode"] == "plan_A")]
    print(sub[["min_amt_T", "P1a_n_t2", "P1a_dmg%", "M2_lift%", "M3_n_t2", "M3_120x", "M3_lift120%", "M3_mdd120", "M3_ex1_120x", "P3_2026_120x"]].to_string(index=False))


if __name__ == "__main__":
    main()
