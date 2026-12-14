#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g5_helper.py — Independent Gate 5 verifier & trade-diff extractor for Track 1."""
from __future__ import annotations

import pickle, sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
TIER3 = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/tier3"
ERA_INJ = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/injector"
RELAY_G5 = SIM / "backtests_astock/rd_cross_ladder_relay_20261214/gate5_critic"
for _p in (ERA_INJ, TIER3, RELAY_G5, RELAY_G5.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _era_engines import ALL_STRATS, load_all_engines  # noqa: E402
from _s5_common import build_full_hub, eg5, fe, stitch_y3  # noqa: E402
from _s5_metrics import eval_all_8_windows, eval_marginal_universality  # noqa: E402
from _s5_portfolio import _filter_nopromote_pool, prepare_portfolio_state  # noqa: E402
from _s5_specs import build_all_candidate_specs  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _relay_exit_builder as reb  # noqa: E402
import _relay_mtm_lib as rmtm  # noqa: E402


def load_track1_env() -> dict[str, Any]:
    st = prepare_portfolio_state(eg5.init_era_gate5())
    hub, _ = build_full_hub(st)
    engines, _ = load_all_engines(ALL_STRATS)
    for eng in engines.values():
        hub._buy_keys.update(zip(eng.dts_buy.tolist(), eng.c6s.tolist()))
        hub._sig_keys.update(zip(eng.dts_sig.tolist(), eng.c6s.tolist()))
    hub._sfc_df = None
    hub._auth_df = None
    hub._cache.clear()
    pkg = pickle.load(open(RELAY_G5.parent / "_cache/relay_master.pkl", "rb"))
    tox_lu = reb.load_strict_tox_lookup()
    strict_df = reb.make_strict_truedef_fn(tox_lu)
    ov_maps = {
        "ov_s1c": reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": strict_df}),
        "ov_s2c": reb.build_exit_override_map(pkg, "1to2", {"mode": "tight_1030_vwap", "cond_fn": strict_df}),
    }
    all_codes = set(st["b2"]["code6"].astype(str).str.zfill(6)) | set(st["b3"]["code6"].astype(str).str.zfill(6))
    for eng in engines.values():
        all_codes.update(eng.c6s.tolist())
    sfc_map = rmtm.load_sfc_daily_map(all_codes)
    specs_map = {sp["cid"]: sp for sp in build_all_candidate_specs(hub, st)}
    return {"st": st, "hub": hub, "engines": engines, "pkg": pkg, "tox_lu": tox_lu, "ov_maps": ov_maps, "sfc_map": sfc_map, "specs_map": specs_map}


def run_and_diff_nopromote(env: dict[str, Any], tag: str, specs: list[dict[str, Any]], track: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    st, hub = env["st"], env["hub"]
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]
    v2 = _filter_nopromote_pool(st["b2_rk1"], specs, hub, mkt_amt_t, prev_all, st["thr_1to2"], track, env["tox_lu"], env["ov_maps"], env["sfc_map"])
    v3 = _filter_nopromote_pool(st["b3_rk1"], specs, hub, mkt_amt_t, prev_all, st["thr_1to2"], track, env["tox_lu"], env["ov_maps"], env["sfc_map"])
    rk1_2 = set(zip(st["b2_rk1"]["buy_date"].astype(str).str[:10], st["b2_rk1"]["sid"].astype(str), st["b2_rk1"]["code6"].astype(str).str.zfill(6)))
    rk1_3 = set(zip(st["b3_rk1"]["buy_date"].astype(str).str[:10], st["b3_rk1"]["sid"].astype(str), st["b3_rk1"]["code6"].astype(str).str.zfill(6)))
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, st["rk2"], base["cal_h"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, st["rk3"], base["cal_l"], prev_all, rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"])
    for tdf, rset in ((r2["tdf"], rk1_2), (r3["tdf"], rk1_3)):
        for r in tdf.itertuples(index=False):
            assert (str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) in rset, f"PROMOTE LEAK: {r.buy_date} {r.sid} {r.code6}"
    lk2 = jwe._strip_luck_joint(base["assets"], st["b2"], st["rb2"]["tdf"], v2, r2["tdf"], st["rk2"], base["cal_h"], prev_all, rp["hs300_map"], base["zdjk_fn"], False, False, mkt_amt_t, rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], st["b3"], st["rb3"]["tdf"], v3, r3["tdf"], st["rk3"], base["cal_l"], prev_all, rp["hs300_map"], base["zdjk_fn"], True, True, mkt_amt_t, rp["ice_3d_max"], True)
    diffs: list[dict[str, Any]] = []
    for ep, btdf, vtdf, lk in [("M2", st["rb2"]["tdf"], r2["tdf"], lk2), ("M3", st["rb3"]["tdf"], r3["tdf"], lk3)]:
        bmap = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): r for r in btdf.itertuples(index=False)}
        vmap = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): r for r in vtdf.itertuples(index=False)}
        for k in lk["dr_list"]:
            rb = bmap[k]
            diffs.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sig_date": str(rb.sig_date)[:10], "exit_date": str(rb.exit_date)[:10], "sid": k[1], "code6": k[2], "name": rb.name, "base_ret80%": round(rb.net_ret * 100, 3), "var_ret80%": np.nan, "t1_mkt_T": round(mkt_amt_t.get(prev_all.get(k[0], ""), np.nan), 4)})
        for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
            for k in lst:
                rv = vmap[k]
                diffs.append({"tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sig_date": str(rv.sig_date)[:10], "exit_date": str(rv.exit_date)[:10], "sid": k[1], "code6": k[2], "name": rv.name, "base_ret80%": np.nan, "var_ret80%": round(rv.net_ret * 100, 3), "t1_mkt_T": round(mkt_amt_t.get(prev_all.get(k[0], ""), np.nan), 4)})
        for k in sorted(set(bmap) & set(vmap)):
            rb, rv = bmap[k], vmap[k]
            if abs(rb.net_ret - rv.net_ret) > 1e-6 or str(rb.exit_date)[:10] != str(rv.exit_date)[:10]:
                diffs.append({"tag": tag, "epoch": ep, "kind": "EXIT_MOD", "buy_date": k[0], "sig_date": str(rv.sig_date)[:10], "exit_date": f"{str(rb.exit_date)[:10]}->{str(rv.exit_date)[:10]}", "sid": k[1], "code6": k[2], "name": rv.name, "base_ret80%": round(rb.net_ret * 100, 3), "var_ret80%": round(rv.net_ret * 100, 3), "t1_mkt_T": round(mkt_amt_t.get(prev_all.get(k[0], ""), np.nan), 4)})
    w8 = eval_all_8_windows(st, r2, r3)
    return {"w8": w8, "r2": r2, "r3": r3, "lk2": lk2, "lk3": lk3}, diffs
