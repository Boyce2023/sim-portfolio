#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""00_build_w4d_cache.py — Build & verify Arch0 (S5.0 Base) and Arch1 (S5_Plus: T9a/T9b + L2_M30) cache."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
W2A = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2a_main_factor_trim"
W2B = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2b_main_exit_and_switch"
WAVE3C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave3c_exit_and_interaction_audit"
for _p in (W2A, W2B, WAVE3C, SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _trim_common as wc  # noqa: E402
import _step3_hooks as s3h  # noqa: E402
import _w3c_lib as w3c  # noqa: E402
import step3_s5_trim_portfolio_verify as s3v  # noqa: E402
import step5_exit_gate5_and_dynprio as s5e  # noqa: E402


def _apply_l2_m30(df: pd.DataFrame, px_map: dict, cal_set: set[str]) -> pd.DataFrame:
    recs = []
    for r in df.to_dict("records"):
        if str(r.get("sid")) == "s_20cm_l2_inst" and not bool(r.get("is_untrig", False)):
            r = s5e._apply_l2_weak_open(r, px_map.get(str(r["code6"]).zfill(6)), cal_set, -0.03)
        recs.append(r)
    return pd.DataFrame(recs)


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
    env.update({"hub": hub, "tox_lu": tox_lu, "ov_maps": ov_maps, "sfc_map": sfc_map, "specs_map": specs_map})

    base = st["ctx"]["base"]
    px_b = pickle.load(open(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    px_map = w3c.build_unified_px_map(base["assets"], px_b)
    cal_set = set(px_b["sh_map"].get("000001", {}).get("dates", [])) | set(cache["cal_h"]) | set(cache["cal_l"])
    t5_clean = cache["v3_clean"][cache["v3_clean"]["sid"] == "s_5ban"].copy()
    lu = s3h.load_trim_lookups()
    l4_hk = wc.s5p._l4_f061_hook()

    hk_t9a = s3h.build_hooks(lu, l4_hk, sh_drops=("f_kpl_theme", "f_top_locked"), l1_drop_spb=True)
    hk_t9b = s3h.build_hooks(lu, l4_hk, sh_drops=("f_n_zt", "f_kpl_theme", "f_top_locked"), l1_drop_spb=True)
    v2_t9a, v3_t9a = s3v._build_s5_pools(env, hk_t9a, t5_clean)
    v2_t9b, v3_t9b = s3v._build_s5_pools(env, hk_t9b, t5_clean)

    v2_plus_a = _apply_l2_m30(v2_t9a, px_map, cal_set)
    v3_plus_a = _apply_l2_m30(v3_t9a, px_map, cal_set)
    v2_plus_b = _apply_l2_m30(v2_t9b, px_map, cal_set)
    v3_plus_b = _apply_l2_m30(v3_t9b, px_map, cal_set)

    # Verify parity of T9b + L2_M30 in standard forward mirror
    r2_b, r3_b = wc.run_s5_pair(env, v2_plus_b, v3_plus_b)
    w8_b = wc.enrich_w8(st, r2_b, r3_b)
    print(f"Parity T9b+L2_M30: M2_80x={w8_b['M2_Hist9S']['nav_80x']} M3_80x={w8_b['M3_Live2Y']['nav_80x']} M3_120x={w8_b['M3_Live2Y']['nav_120x']}")

    # Also save raw candidate pool summary from b2_rk1 / b3_rk1 for Live4 benchmark comparison
    raw_b2 = st["b2"][["buy_date", "code6", "sid", "net_ret", "is_untrig"]].copy() if "is_untrig" in st["b2"].columns else st["b2"][["buy_date", "code6", "sid", "net_ret"]].copy()
    raw_b3 = st["b3"][["buy_date", "code6", "sid", "net_ret", "is_untrig"]].copy() if "is_untrig" in st["b3"].columns else st["b3"][["buy_date", "code6", "sid", "net_ret"]].copy()

    out_pkl = OUT_DIR / "w4d_s5_plus_cache.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "v2_t9a": v2_t9a, "v3_t9a": v3_t9a,
            "v2_t9b": v2_t9b, "v3_t9b": v3_t9b,
            "v2_plus_a": v2_plus_a, "v3_plus_a": v3_plus_a,
            "v2_plus_b": v2_plus_b, "v3_plus_b": v3_plus_b,
            "raw_b2": raw_b2, "raw_b3": raw_b3,
        }, f)
    print(f"Saved {out_pkl} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
