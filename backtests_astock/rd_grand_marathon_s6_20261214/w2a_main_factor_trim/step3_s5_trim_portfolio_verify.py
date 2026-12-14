#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_s5_trim_portfolio_verify.py — Test candidate factor-trim variants in full S5.0 forward mirror."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _trim_common as wc  # noqa: E402
import _step3_hooks as s3h  # noqa: E402


def _build_s5_pools(env: dict[str, Any], hooks: dict[str, Any], t5_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    st, cache = env["st"], env["cache"]
    ctx = st["ctx"]
    b2, b3 = wc.s5p.assemble_with_hooks(ctx, hooks)
    b2_rk1 = wc.s5p.keep_rk1_pool(b2, st["rk2"])
    b3_rk1 = wc.s5p.keep_rk1_pool(b3, st["rk3"])
    rp = ctx["base"]["raw_pit"]
    specs_p13 = [
        {**env["specs_map"]["G2_1to2_S1c_exit0935"], "track": "AMT_13T"},
        {**env["specs_map"]["G1_ANC_2to3_auth_nf_p10"], "track": "T3_PROG_05_10_10"},
        {**env["specs_map"]["G1_REF3_2to3_kpl_c20_p10"], "track": "T3_PROG_05_10_10"},
        {**env["specs_map"]["G1_E02_L4_mainop_r8"], "track": "T3_PROG_05_10_15"},
    ]
    v2 = wc.s5p._filter_nopromote_pool(b2_rk1, specs_p13, env["hub"], rp["mkt_amt_t"], ctx["base"]["prev_all"], st["thr_1to2"], "TIERED_CUSTOM", env["tox_lu"], env["ov_maps"], env["sfc_map"])
    v3_g5 = wc.s5p._filter_nopromote_pool(b3_rk1, specs_p13, env["hub"], rp["mkt_amt_t"], ctx["base"]["prev_all"], st["thr_1to2"], "TIERED_CUSTOM", env["tox_lu"], env["ov_maps"], env["sfc_map"])
    v3_clean = pd.concat([v3_g5[~v3_g5["sid"].isin(["s_5ban", "s_duli_20cm"])], t5_clean], ignore_index=True)
    return v2, v3_clean


def main() -> None:
    t0 = time.time()
    env = wc.load_s5_env()
    st, cache = env["st"], env["cache"]
    hub, _ = wc.gh.build_full_hub(st)
    pkg = pickle.load(open(wc.gh.RELAY_G5.parent / "_cache/relay_master.pkl", "rb"))
    import _relay_exit_builder as reb, _relay_mtm_lib as rmtm
    tox_lu = reb.load_strict_tox_lookup()
    strict_df = reb.make_strict_truedef_fn(tox_lu)
    ov_maps = {
        "ov_s1c": reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": strict_df}),
        "ov_s2c": reb.build_exit_override_map(pkg, "1to2", {"mode": "tight_1030_vwap", "cond_fn": strict_df}),
    }
    all_codes = set(st["b2"]["code6"].astype(str).str.zfill(6)) | set(st["b3"]["code6"].astype(str).str.zfill(6))
    sfc_map = rmtm.load_sfc_daily_map(all_codes)
    from _s5_specs import build_all_candidate_specs
    specs_map = {sp["cid"]: sp for sp in build_all_candidate_specs(hub, st)}
    env["hub"], env["tox_lu"], env["ov_maps"], env["sfc_map"], env["specs_map"] = hub, tox_lu, ov_maps, sfc_map, specs_map
    base = st["ctx"]["base"]
    t5_clean = cache["v3_clean"][cache["v3_clean"]["sid"] == "s_5ban"].copy()
    lu = s3h.load_trim_lookups()
    l4_hk = wc.s5p._l4_f061_hook()

    variants = [
        ("00_REBUILT_BASE", 0, {}),
        ("T2_2TO3_DROP_P43", 1, {"drops_23": ("P4_3",)}),
        ("T3_2TO3_DROP_U5", 1, {"drops_23": ("U5",)}),
        ("T4_SHIGH_DROP_3DRAG", 7, {"sh_drops": ("f_n_zt", "f_kpl_theme", "f_top_locked")}),
        ("T5_L2_DROP_ABEAR", 1, {"l2_mode": "A_bear"}),
        ("T6_L2_DROP_DCORE", 1, {"l2_mode": "D_core"}),
        ("T7_L2_DROP_ABEAR_DCORE", 2, {"l2_mode": "A_bear+D_core"}),
        ("T8_L1_DROP_KPL_SPB", 1, {"l1_drop_spb": True}),
        ("T9a_SAFE_TRIM_13F", 13, {"sh_drops": ("f_kpl_theme", "f_top_locked"), "l1_drop_spb": True}),
        ("T9b_SAFE_TRIM_14F", 14, {"sh_drops": ("f_n_zt", "f_kpl_theme", "f_top_locked"), "l1_drop_spb": True}),
    ]

    rows = []
    for tag, dof_saved, kw in variants:
        hk = s3h.build_hooks(lu, l4_hk, **kw)
        v2, v3 = _build_s5_pools(env, hk, t5_clean)
        r2, r3 = wc.run_s5_pair(env, v2, v3)
        w8 = wc.enrich_w8(st, r2, r3)
        lk2 = wc.jwe._strip_luck_joint(base["assets"], cache["v2_p13"], cache["r2_p13"]["tdf"], v2, r2["tdf"], st["rk2"], cache["cal_h"], cache["prev_all"], cache["hs300_map"], base["zdjk_fn"], False, False, cache["mkt_amt_t"], cache["ice_3d_max"], False)
        lk3 = wc.jwe._strip_luck_joint(base["assets"], cache["v3_clean"], cache["r3_clean"]["tdf"], v3, r3["tdf"], env["rk_p01"], cache["cal_l"], cache["prev_all"], cache["hs300_map"], base["zdjk_fn"], True, False, cache["mkt_amt_t"], cache["ice_3d_max"], True)
        for per, m in w8.items():
            lk = lk2 if per in ("P1a_21_24Q3", "P1b_24Q4_924", "M2_Hist9S") else (lk3 if per in ("P2_2025", "P3_2026_OOS", "P4_26H2", "M3_Live2Y") else None)
            sc80 = lk["stripCasc_26x"] if (lk and per == "P3_2026_OOS" and np.isfinite(lk["stripCasc_26x"])) else (lk["stripCasc_80x"] if (lk and per in ("M2_Hist9S", "M3_Live2Y")) else np.nan)
            rows.append({
                "variant": tag, "dof_saved": dof_saved, "period": per,
                "n": m["n"], "wr%": m["wr%"], "avg%": m["avg%"], "exTop1_avg%": m["exTop1_avg%"],
                "nav_80x": m["nav_80x"], "nav_120x": m["nav_120x"], "c300_x": m["c300_x"],
                "geo_ex300_80x": m["geo_ex300_80x"], "arith_ex300_80pp": m["arith_ex300_80pp"],
                "mdd_80%": m["mdd_80%"], "mdd_120%": m["mdd_120%"], "stripCasc_80x": sc80,
                "drop_n": lk["drop_n"] if lk else 0, "add_n": lk["add_n"] if lk else 0, "casc_n": lk["casc_n"] if lk else 0,
            })
        print(f"  [{tag:24s}] M2={w8['M2_Hist9S']['nav_80x']:.1f}x(stC={lk2['stripCasc_80x']}) M3={w8['M3_Live2Y']['nav_80x']:.1f}x(stC={lk3['stripCasc_80x']}) 26OOS={w8['P3_2026_OOS']['nav_80x']:.1f}x(d/a/c={lk3['drop_n']}/{lk3['add_n']}/{lk3['casc_n']})", flush=True)

    pd.DataFrame(rows).to_csv(CUR / "s5_trim_portfolio_verify.csv", index=False)
    print(f"[Step3 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
