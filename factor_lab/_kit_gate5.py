#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_kit_gate5.py — Gate 5 Full-Portfolio S4.4 Day-by-Day Forward-Mirror + Cascade Luck-Strip Verifier."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from _kit_core import SIM

W5B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
W4A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave4a_s44_final_showdown"


def run_gate5_full_portfolio(
    transform_fn: Callable[[pd.DataFrame, str], pd.DataFrame],
    tag: str,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run exact Wave 5B M2 (Hist9S 21-24) & M3 (Live2Y 25-26) + _strip_luck_forward against S4.4 baseline.

    `transform_fn(df_pool, epoch_tag)` takes the uncompeted S4.4 candidate pool (`epoch_tag` in
    {'Hist9S_030','Hist9S_080','Live2Y_030','Live2Y_080'}) and returns the modified pool after
    applying the candidate new factor (filtered/re-scored).
    """
    for p in (W5B_DIR, W4A_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import _fm_daybyday_engine as fe
    import _fm_pit_audit as pa
    import _w4a_builder as wb
    import run_wave5b_audit as w5
    import step2b_9strat_swap_sim as s2b

    raw_pit = pa.recompute_causal_sfc_tables()
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    comp = wb.load_w4a_bundle()
    assets = comp["assets"]
    cal_all = raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    enr = pa.enrich_missing_pit_features(
        [comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]), pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1])],
        prev_all, raw_pit["ice_3d_max"],
    )
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr[0], enr[1]
    comp["o34_d"] = (enr[2].to_dict("records"), enr[3].to_dict("records"))
    comp["o45_h"] = (enr[4].to_dict("records"), enr[5].to_dict("records"))

    results: dict[str, Any] = {"gate": "Gate5_FullPortfolio_Wave5B", "tag": tag}
    checks_ok = True
    for ep_lbl, is_live, lo_d, hi_d in [
        ("Hist9S", False, "2021-11-16", "2024-12-31"),
        ("Live2Y", True, "2025-02-13", "2026-12-03"),
    ]:
        if not is_live:
            cfg = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
            b30, pm, sp = w5._build_2124_df(comp, cfg, "030", lo_d)
            b80, _, _ = w5._build_2124_df(comp, cfg, "080", lo_d)
            cal_use = [d for d in cal_all if lo_d <= d <= hi_d]
        else:
            cfg = wb.cfg_full(s6_u5_abn12_p14=False)
            b30, pm, sp = wb.build_step_dfs(comp, cfg, "TrackB_Tier0_SZ", "030")
            b80, _, _ = wb.build_step_dfs(comp, cfg, "TrackB_Tier0_SZ", "080")
            cal_use = [d for d in assets["cal_full"] if lo_d <= d <= hi_d]
        v30 = transform_fn(b30.copy(), f"{ep_lbl}_030")
        v80 = transform_fn(b80.copy(), f"{ep_lbl}_080")
        rk = s2b.make_custom_rank_key(pm, "s4_default", sp)
        kw = dict(zdjk_fn=zdjk_fn, apply_u1_zdjk=is_live, apply_u6_5ban_amt=is_live, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
        rb80 = fe.run_daybyday_forward_mirror(assets, b80, rk, cal_use, prev_all, raw_pit["hs300_map"], "080", **kw)
        rv80 = fe.run_daybyday_forward_mirror(assets, v80, rk, cal_use, prev_all, raw_pit["hs300_map"], "080", **kw)
        lk = w5._strip_luck_forward(assets, b80, rb80["tdf"], v30, v80, rv80["tdf"], pm, sp, cal_use, prev_all, raw_pit["hs300_map"], zdjk_fn, is_live, is_live, raw_pit["mkt_amt_t"])
        b_nav = float(np.prod(1.0 + rb80["dr"]))
        v_nav = float(np.prod(1.0 + rv80["dr"]))
        b_eq = np.cumprod(1.0 + rb80["dr"])
        v_eq = np.cumprod(1.0 + rv80["dr"])
        b_mdd = float(np.min(b_eq / np.maximum.accumulate(np.concatenate([[1.0], b_eq]))[1:] - 1.0) * 100.0)
        v_mdd = float(np.min(v_eq / np.maximum.accumulate(np.concatenate([[1.0], v_eq]))[1:] - 1.0) * 100.0)
        strip_nav = float(lk.get("stripCasc_80x", v_nav))
        ep_ok = (v_nav >= b_nav * 1.00) and (strip_nav >= b_nav * 1.00) and (abs(v_mdd) <= abs(b_mdd) + 1.0)
        checks_ok = checks_ok and ep_ok
        results[ep_lbl] = {
            "base_80x": round(b_nav, 2), "var_80x": round(v_nav, 2), "stripCasc_80x": round(strip_nav, 2),
            "base_mdd%": round(b_mdd, 2), "var_mdd%": round(v_mdd, 2), "pass": ep_ok,
        }
    results["pass"] = checks_ok
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "gate5_full_portfolio.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results
