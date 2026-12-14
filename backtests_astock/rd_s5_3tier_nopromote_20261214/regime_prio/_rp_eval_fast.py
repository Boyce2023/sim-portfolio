#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_rp_eval_fast.py — Fast regime-aware priority evaluator with IS/OOS & stripCasc/stripTop1."""
from __future__ import annotations

import pickle
from typing import Any, Callable
import numpy as np
import pandas as pd

import _rp_common as rpc
import _jw_eval as jwe  # noqa: E402


def load_fast_state() -> tuple[dict[str, Any], dict[str, Any]]:
    st = rpc.s5p.prepare_portfolio_state(rpc.s5c.eg5.init_era_gate5())
    cache = pickle.load(open(rpc.OUT_DIR / "_rp_pools_cache.pkl", "rb"))
    return st, cache


def make_regime_rank_fn(
    amt_t1_by_dt: dict[str, float],
    default_pm: dict[str, float],
    default_sp: dict[str, float],
    regime_rules: list[tuple[float, float, dict[str, float] | None, dict[str, float] | None, bool]],
    default_phase: bool = True,
    keep_ranglu_yield_on_promote: bool = True,
) -> Callable[[dict[str, Any], str, Any], tuple]:
    """Strict PIT rank_fn(r, buy_d, None) using pre-open mkt_amt_t1[buy_d]."""
    ranglu = rpc.jwc.RANGLU_SIDS
    t1s = rpc.jwc.T1_S_TIERS

    def _fn(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        bd = str(dt or r["buy_date"])[:10]
        amt = amt_t1_by_dt.get(bd, np.nan)
        pm, sp, use_ph = default_pm, default_sp, default_phase
        if np.isfinite(amt):
            for lo, hi, p_ov, s_ov, ph in regime_rules:
                if lo <= amt < hi:
                    if p_ov is not None:
                        pm = p_ov
                    if s_ov is not None:
                        sp = s_ov
                    use_ph = ph
                    break

        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        p_val = float(pm[sid])
        is_w = 1 if bool(r.get("is_wide", False)) else 0

        if not use_ph:
            sub_v = float(sp.get(sid, 0.0)) if (sid in ranglu and p_val >= 10.0) else 0.0
            grp = 0.0 if p_val < 10.0 else p_val
            return (is_w, grp, 0, p_val if p_val < 10.0 else sub_v, -sc, bh, tie_last)

        grp = 0.0 if p_val < 10.0 else p_val
        if sid in ranglu:
            sp_v = float(sp[sid]) if sp else 0.0
            base_mid = p_val if (p_val < 10.0 and keep_ranglu_yield_on_promote) else sp_v
            phase = 0
        elif sid in ("s_4to5", "s_fangong"):
            base_mid = p_val
            phase = 0
        else:
            base_mid = p_val
            phase = 0 if (bh == 925 or tier in t1s) else 1
        return (is_w, grp, phase, base_mid, -sc, bh, tie_last)

    return _fn


def _compute_is21_25_stats(r2: dict[str, Any], r3: dict[str, Any], w8: dict[str, Any]) -> dict[str, Any]:
    """Combine M2 (21-24) and P2_2025 for strict IS (<=2025-12-31) universality."""
    t2, t3 = r2["tdf"], r3["tdf"]
    t25 = t3[t3["buy_date"] <= "2025-12-31"].copy() if not t3.empty else t3
    tis = pd.concat([t2, t25], ignore_index=True)
    u = rpc.s5c.compute_universal_trade_stats(tis)
    m2, p2 = w8["M2_Hist9S"], w8["P2_2025"]
    return {
        "n": u["n"], "wr%": u["wr%"], "dew_avg%": u["dew_avg%"], "exTop1_dew%": u["exTop1_dew%"],
        "median%": u["median%"], "plr": u["plr"],
        "nav_80x": round(float(m2["nav_80x"]) * float(p2["nav_80x"]), 2),
        "nav_120x": round(float(m2["nav_120x"]) * float(p2["nav_120x"]), 2),
        "geo_ex300_80x": round(float(m2["geo_ex300_80x"]) * float(p2["geo_ex300_80x"]), 2),
        "geo_ex300_120x": round(float(m2["geo_ex300_120x"]) * float(p2["geo_ex300_120x"]), 2),
        "mdd_80%": round(min(float(m2["mdd_80%"]), float(p2["mdd_80%"])), 2),
    }


def eval_rank_variant(
    st: dict[str, Any], v2: pd.DataFrame, v3: pd.DataFrame,
    ref_r2: dict[str, Any], ref_r3: dict[str, Any],
    tag: str, rk2: Callable, rk3: Callable,
    u6_5ban: bool = True,
) -> dict[str, Any]:
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]

    r2 = rpc.fe.run_daybyday_forward_mirror(
        base["assets"], v2, rk2, base["cal_h"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"],
    )
    r3 = rpc.fe.run_daybyday_forward_mirror(
        base["assets"], v3, rk3, base["cal_l"], prev_all, rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=u6_5ban,
        mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"],
    )
    w8 = rpc.s5m.eval_all_8_windows(st, r2, r3)

    lk2 = jwe._strip_luck_joint(
        base["assets"], v2, ref_r2["tdf"], v2, r2["tdf"], rk2, base["cal_h"],
        prev_all, rp["hs300_map"], base["zdjk_fn"], False, False, mkt_amt_t, rp["ice_3d_max"], False,
    )
    lk3 = jwe._strip_luck_joint(
        base["assets"], v3, ref_r3["tdf"], v3, r3["tdf"], rk3, base["cal_l"],
        prev_all, rp["hs300_map"], base["zdjk_fn"], True, u6_5ban, mkt_amt_t, rp["ice_3d_max"], True,
    )

    def _run_blk(vdf, rk, cal, az, u6, blk):
        if not blk:
            return None
        bset = set(blk)
        m = pd.Series(list(zip(vdf["buy_date"].astype(str).str[:10], vdf["code6"].astype(str).str.zfill(6)))).isin(bset).to_numpy(bool)
        return rpc.fe.run_daybyday_forward_mirror(
            base["assets"], vdf[~m], rk, cal, prev_all, rp["hs300_map"], "080",
            zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=az, apply_u6_5ban_amt=u6,
            mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"],
        )

    c2_blk = [(str(k[0])[:10], str(k[2]).zfill(6)) for k in lk2["cascs"]]
    c3_blk = [(str(k[0])[:10], str(k[2]).zfill(6)) for k in lk3["cascs"]]
    rc2 = _run_blk(v2, rk2, base["cal_h"], False, False, c2_blk) or r2
    rc3 = _run_blk(v3, rk3, base["cal_l"], True, u6_5ban, c3_blk) or r3
    w8_sc = rpc.s5m.eval_all_8_windows(st, rc2, rc3)

    hi_l = st["hi_l"]
    st1_marg: dict[str, float] = {}
    for wk, lk, r_ep, vdf, rk, cal, az, u6, lo, hi in [
        ("P1a", lk2, r2, v2, rk2, base["cal_h"], False, False, "2021-11-16", "2024-09-23"),
        ("M2", lk2, r2, v2, rk2, base["cal_h"], False, False, "2021-11-16", "2024-12-31"),
        ("M3", lk3, r3, v3, rk3, base["cal_l"], True, u6_5ban, "2025-02-13", hi_l),
        ("P2", lk3, r3, v3, rk3, base["cal_l"], True, u6_5ban, "2025-02-13", "2025-12-31"),
        ("P3", lk3, r3, v3, rk3, base["cal_l"], True, u6_5ban, "2026-01-01", hi_l),
        ("P4", lk3, r3, v3, rk3, base["cal_l"], True, u6_5ban, "2026-07-01", hi_l),
    ]:
        base_n = float(rpc.fe.calc_full_d15_metrics(r_ep["dr"], r_ep["dr"], r_ep["c300"], r_ep["tdf"], r_ep["cal"], lo, hi)["nav_80x"])
        adds = [k for k in lk["ad_list"] if lo <= str(k[0])[:10] <= hi and lk["v_keys"][k][1] > 0]
        drops = [k for k in lk["dr_list"] if lo <= str(k[0])[:10] <= hi and lk["b_keys"][k][1] < 0]
        cvals = [base_n]
        if adds:
            best_a = max(adds, key=lambda x: lk["v_keys"][x][1])
            ra = _run_blk(vdf, rk, cal, az, u6, [(str(best_a[0])[:10], str(best_a[2]).zfill(6))])
            if ra is not None:
                cvals.append(float(rpc.fe.calc_full_d15_metrics(ra["dr"], ra["dr"], ra["c300"], ra["tdf"], ra["cal"], lo, hi)["nav_80x"]))
        if drops:
            worst_d = min(drops, key=lambda x: lk["b_keys"][x][1])
            cvals.append(round(base_n * (1.0 + float(lk["b_keys"][worst_d][1])), 2))
        st1_marg[wk] = round(min(cvals), 2)

    ry3_ref, ry3_v = rpc.s5c.stitch_y3(ref_r2, ref_r3), rpc.s5c.stitch_y3(r2, r3)
    marg = {}
    for wkey, btdf, vtdf, lo, hi in [
        ("P1a", ref_r2["tdf"], r2["tdf"], "2021-11-16", "2024-09-23"),
        ("Y3", ry3_ref["tdf"], ry3_v["tdf"], "2024-01-01", hi_l),
        ("P2", ref_r3["tdf"], r3["tdf"], "2025-02-13", "2025-12-31"),
        ("P3", ref_r3["tdf"], r3["tdf"], "2026-01-01", hi_l),
        ("P4", ref_r3["tdf"], r3["tdf"], "2026-07-01", hi_l),
        ("M2", ref_r2["tdf"], r2["tdf"], "2021-11-16", "2024-12-31"),
        ("M3", ref_r3["tdf"], r3["tdf"], "2025-02-13", hi_l),
    ]:
        marg[wkey] = rpc.s5m.eval_marginal_universality(btdf, vtdf, lo, hi)

    return {
        "tag": tag, "w8": w8, "is21_25": _compute_is21_25_stats(r2, r3, w8),
        "stCasc_80x": {wk: w8_sc[wk]["nav_80x"] for wk in w8_sc},
        "stTop1_marg_80x": st1_marg,
        "casc_n": {"M2": lk2["casc_n"], "M3": lk3["casc_n"]},
        "swap_n": {"M2": lk2["swap_n"], "M3": lk3["swap_n"]},
        "marg": marg, "r2": r2, "r3": r3, "lk2": lk2, "lk3": lk3,
    }
