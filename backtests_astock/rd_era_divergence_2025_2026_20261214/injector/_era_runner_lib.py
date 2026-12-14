#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_era_runner_lib.py — Core candidate bidirectional ladder + 3-track switch + T1/T3/T9 + plateau evaluator."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from _era_common import (
    apply_regime_switch, assert_non_financial,
    judge_era_divergence, make_era_ladder_specs,
)
from _era_engines import StrategyEngine
from _era_feature_hub import EraFeatureHub


def check_traps_t1_t3_t9(
    row: dict[str, Any],
    base_row: dict[str, Any],
    eng: StrategyEngine,
    variant: str,
) -> list[str]:
    """Explicitly check traps T1 (adding losing trades), T3 (dropping winning trades), T9 (L1 bare thr illusion)."""
    traps: list[str] = []
    # T1: adding trades that lose money in 2025 or 2026 OOS
    for yr in ("2025", "2026"):
        an = int(row.get(f"{yr}_add_n", 0) or 0)
        aa = row.get(f"{yr}_add_avg", np.nan)
        if an >= 2 and np.isfinite(aa) and float(aa) < 0.0:
            traps.append(f"T1_{yr}_ADD_LOSS(n={an},avg={aa:+.2f}%)")
    # T3: dropping trades that are clearly profitable in 2025 or 2026 OOS
    for yr in ("2025", "2026"):
        dn = int(row.get(f"{yr}_drop_n", 0) or 0)
        da = row.get(f"{yr}_drop_avg", np.nan)
        if dn >= 2 and np.isfinite(da) and float(da) > 2.0:
            traps.append(f"T3_{yr}_DROP_WIN(n={dn},avg={da:+.2f}%)")
    # T9: Universal bare-threshold check for ANY positive score addition on ANY strategy
    if variant.startswith("POS_"):
        if eng.name == "L1" and hasattr(eng, "bare_thr_refs"):
            ref67 = eng.bare_thr_refs.get("THR_67", {})
            if ref67 and float(row["2026_nav80"]) <= float(ref67["2026_nav80"]) * 1.005:
                traps.append(f"T9_L1_LE_THR67(26:{row['2026_nav80']:.2f}x<=THR67:{ref67['2026_nav80']:.2f}x)")
        # Also check uniform constant shift equal to mean positive delta
        w_val = float(variant.split("+")[-1])
        bare_d = np.full(eng.n_rows, w_val * 0.5, dtype=float)
        if row.get("track") and row["track"] != "ALL_TIME":
            bare_d, _ = apply_regime_switch(bare_d, None, eng.dts_buy, eng.mkt_amt_t1, row["track"])
        bm_bare, _ = eng.eval_variant(bare_d, None)
        if (float(row["2025_nav80"]) <= float(bm_bare["2025_nav80"]) * 1.005
                and float(row["2026_nav80"]) <= float(bm_bare["2026_nav80"]) * 1.005
                and (float(bm_bare["2025_nav80"]) > float(base_row["2025_nav80"]) * 1.005
                     or float(bm_bare["2026_nav80"]) > float(base_row["2026_nav80"]) * 1.005)):
            traps.append(f"T9_LE_BARE_SHIFT(25:{row['2025_nav80']:.2f}<=b{bm_bare['2025_nav80']:.2f}&26:{row['2026_nav80']:.2f}<=b{bm_bare['2026_nav80']:.2f})")
    return traps


def extract_marginal_trades(
    base_pk: pd.DataFrame | None,
    var_pk: pd.DataFrame | None,
    eng: StrategyEngine,
) -> list[dict[str, Any]]:
    dt_c, c6_c, r_c = eng.dt_col, eng.c6_col, eng.ret_col
    nm_c = "name" if (base_pk is not None and "name" in base_pk.columns) else None
    bmap, vmap = {}, {}
    if base_pk is not None and not base_pk.empty:
        for row in base_pk.itertuples(index=False):
            k = (str(getattr(row, dt_c))[:10], str(getattr(row, c6_c)).zfill(6))
            bmap[k] = (str(getattr(row, nm_c)) if nm_c else "", float(getattr(row, r_c)))
    if var_pk is not None and not var_pk.empty:
        for row in var_pk.itertuples(index=False):
            k = (str(getattr(row, dt_c))[:10], str(getattr(row, c6_c)).zfill(6))
            vmap[k] = (str(getattr(row, nm_c)) if nm_c else "", float(getattr(row, r_c)))
    out = []
    for k in sorted(set(bmap) - set(vmap)):
        out.append({"act": "DROP", "dt": k[0], "c6": k[1], "name": bmap[k][0], "ret80%": round(bmap[k][1] * 100.0, 2)})
    for k in sorted(set(vmap) - set(bmap)):
        out.append({"act": "ADD", "dt": k[0], "c6": k[1], "name": vmap[k][0], "ret80%": round(vmap[k][1] * 100.0, 2)})
    return out


def evaluate_candidate(
    spec: dict[str, Any],
    eng: StrategyEngine,
    hub: EraFeatureHub,
) -> dict[str, Any]:
    """Run full bidirectional smooth ladder + 3 regime tracks + T1/T3/T9 + 1.1T..1.5T plateau for one candidate."""
    cid = str(spec["cid"])
    col = str(spec["col"])
    src = str(spec["source"])
    assert_non_financial(col)

    if src == "native":
        # Fetch native column directly from engine's ortho_df (only supported when lengths match)
        assert col in eng._ortho_df.columns and len(eng._ortho_df) == eng.n_rows, f"Native col mismatch {eng.name}:{col}"
        v_raw = pd.to_numeric(eng._ortho_df[col], errors="coerce").to_numpy(float)
    else:
        v_raw = hub.get_vector(src, col, eng.dts_buy, eng.dts_sig, eng.c6s)

    fin_pct = float(np.isfinite(v_raw).mean() * 100.0)
    ortho = eng.check_ortho(v_raw)
    ladder, q_stats = make_era_ladder_specs(
        v_raw, eng.dts_buy, is_20cm=eng.is_20cm,
        is_bin=bool(spec.get("is_bin", False)),
        is_rank=bool(spec.get("is_rank", False)),
        is_neg=bool(spec.get("is_neg", False)),
    )
    bm = eng.base_metrics
    track_results: dict[str, Any] = {}
    spec_map = {nm: (dlt, km) for nm, dlt, km in ladder}

    for trk in ("ALL_TIME", "AMT_13T", "ERA_2025P"):
        rows = []
        for nm, dlt, km in ladder:
            d_tr, km_tr = apply_regime_switch(dlt, km, eng.dts_buy, eng.mkt_amt_t1, trk)
            m, _ = eng.eval_variant(d_tr, km_tr)
            m["track"] = trk
            traps = check_traps_t1_t3_t9(m, bm, eng, nm)
            rows.append({"variant": nm, "traps": traps, **m})
        jd = judge_era_divergence(rows, bm, max_abs_r=ortho["max_abs_r"])
        # Pick best variant by geometric dual-year 2025*2026 improvement (preferring passing & trap-free)
        def _rank_key(r: dict[str, Any]) -> tuple[int, int, float]:
            r25 = float(r["2025_nav80"]) / max(float(bm["2025_nav80"]), 1e-9)
            r26 = float(r["2026_nav80"]) / max(float(bm["2026_nav80"]), 1e-9)
            dual = int(r25 > 1.005 and r26 > 1.005)
            clean = int(len(r["traps"]) == 0)
            chg = int(r["2025_drop_n"]) + int(r["2025_add_n"]) + int(r["2026_drop_n"]) + int(r["2026_add_n"])
            score = min(r25, r26) * np.sqrt(r25 * r26) if chg >= 2 else 0.0
            return (dual and clean and (int(r["5Y_drop_n"]) + int(r["5Y_add_n"]) >= 5), dual, score)
        best_r = max(rows, key=_rank_key)
        track_results[trk] = {"judge": jd, "best": best_r, "n_variants": len(rows)}

    # Run 1.1T..1.5T liquidity plateau on best AMT_13T (or ALL_TIME) variant
    best_amt_var = track_results["AMT_13T"]["best"]["variant"]
    dlt_b, km_b = spec_map[best_amt_var]
    plateau: dict[str, Any] = {}
    for p_trk in ("AMT_11T", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_15T"):
        dp, kmp = apply_regime_switch(dlt_b, km_b, eng.dts_buy, eng.mkt_amt_t1, p_trk)
        mp, pkp = eng.eval_variant(dp, kmp)
        plateau[p_trk] = {
            "21_24Q3_nav80": mp["21_24Q3_nav80"], "24Q4_nav80": mp["24Q4_nav80"],
            "2025_nav80": mp["2025_nav80"], "2026_nav80": mp["2026_nav80"],
            "26H2_nav80": mp["26H2_nav80"], "5Y_nav80": mp["5Y_nav80"],
            "2025_st1_m": mp["2025_st1_marg_ratio"], "2026_st1_m": mp["2026_st1_marg_ratio"],
            "5Y_chg": int(mp["5Y_drop_n"]) + int(mp["5Y_add_n"]),
        }
        if p_trk == "AMT_13T":
            marg_trades_13t = extract_marginal_trades(eng.base_pk, pkp, eng)

    return {
        "cid": cid, "strategy": eng.name, "mechanism": spec.get("mechanism", ""),
        "origin": spec.get("origin", ""), "source": src, "col": col,
        "fin_pct": round(fin_pct, 1), "q_stats_21_24": q_stats, "ortho": ortho,
        "base": bm, "tracks": track_results,
        "plateau_variant": best_amt_var, "plateau": plateau,
        "marginal_trades_13t": marg_trades_13t,
    }
