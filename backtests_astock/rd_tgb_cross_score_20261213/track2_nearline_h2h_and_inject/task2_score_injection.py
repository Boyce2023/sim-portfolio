#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task2_score_injection.py — True Score-Table Injection, Bidirectional Smooth Ladders, Marginal Anatomy & Anti-Trap Checks."""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _t2_common import DENSE_HI, DENSE_LO, LONG_HI, LONG_LO, OUT_DIR, load_tgb_bundle
from _t2_inject_engine import build_single_leg_df, eval_single_leg_variant
from _t2_pools import attach_tgb_to_ctx_pit
from _atomic_joint_engine import assemble_with_hooks, init_s45_context
from run_partA_gate5 import _l4_f061_hook
from step2_line2_injection import _l1_mod, _l2_mod, _s12_mod, _s23_mod, _s34_mod, _s45_mod, _sh_mod
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402

STRAT_LADDERS: list[tuple[str, float, list[float]]] = [
    ("s_1to2", 304.8, [-35.0, -20.0, -10.0, 10.0, 20.0, 35.0]),
    ("s_2to3", 90.0, [-15.0, -10.0, -5.0, 5.0, 10.0, 15.0]),
    ("s_3to4", 90.0, [-15.0, -10.0, -5.0, 5.0, 10.0, 15.0]),
    ("s_4to5", 114.0, [-15.0, -10.0, -5.0, 5.0, 10.0, 15.0]),
    ("s_high", 88.0, [-15.0, -10.0, -5.0, 5.0, 10.0, 15.0]),
    ("s_20cm_l4_v11", 70.0, [-8.0, -5.0, -3.0, 3.0, 5.0, 8.0]),
    ("s_20cm_l2_inst", 70.0, [-8.0, -5.0, -3.0, 3.0, 5.0, 8.0]),
    ("s_20cm_l1_lowopen", 70.0, [-8.0, -5.0, -3.0, 3.0, 5.0, 8.0]),
]

# Each factor: (factor_id, family, kind, delta_base_fn, veto_drop_cond_fn)
FACTOR_SPECS: list[tuple[str, str, str, Callable[[pd.DataFrame], np.ndarray], Callable[[pd.DataFrame], np.ndarray]]] = [
    ("F1a_strict_SA_bin", "F1_strict_bull", "bin",
     lambda p: p["strict_grade"].isin(["S", "A"]).to_numpy(float),
     lambda p: p["strict_grade"].isin(["S", "A"]).to_numpy(bool)),
    ("F1b_strict_bull_scaled", "F1_strict_bull", "scaled",
     lambda p: np.clip(p["strict_bull_pts"].to_numpy(float), 0.0, 4.0) / 2.0,
     lambda p: (p["strict_bull_pts"].to_numpy(int) >= 2)),
    ("F2a_rel_bull_bin", "F2_rel_bull", "bin",
     lambda p: ((p["rel_bull_score"].to_numpy(float) >= 0.8) & (p["rel_avoid_score"].to_numpy(float) == 0.0)).astype(float),
     lambda p: ((p["rel_bull_score"].to_numpy(float) >= 0.8) & (p["rel_avoid_score"].to_numpy(float) == 0.0))),
    ("F2b_rel_bull_cont", "F2_rel_bull", "cont",
     lambda p: np.clip(p["rel_bull_score"].to_numpy(float), 0.0, 2.0),
     lambda p: (p["rel_bull_score"].to_numpy(float) >= 0.8)),
    ("F3a_raw_pop2_ctrl", "F3_raw_ctrl", "bin",
     lambda p: (p["raw_n_bull"].to_numpy(int) >= 2).astype(float),
     lambda p: (p["raw_n_bull"].to_numpy(int) >= 2)),
    ("F3b_raw_tot3_crowd", "F3_raw_ctrl", "bin",
     lambda p: (p["raw_n_kol_total"].to_numpy(int) >= 3).astype(float),
     lambda p: (p["raw_n_kol_total"].to_numpy(int) >= 3)),
    ("F4_strict_avoid_ab", "F4_avoid_AB", "bin",
     lambda p: (p["strict_avoid_pts"].to_numpy(float) < 0.0).astype(float),
     lambda p: (p["strict_avoid_pts"].to_numpy(float) < 0.0)),
    ("F5_strict_avoid_d", "F5_avoid_D", "bin",
     lambda p: (p["strict_avoid_d"].to_numpy(int) >= 1).astype(float),
     lambda p: (p["strict_avoid_d"].to_numpy(int) >= 1)),
    ("F6a_theme_main", "F6_theme", "bin",
     lambda p: (p["stock_th_main"].to_numpy(int) == 1).astype(float),
     lambda p: (p["stock_th_main"].to_numpy(int) == 1)),
    ("F6b_theme_fade", "F6_theme", "bin",
     lambda p: (p["stock_th_fade_flag"].to_numpy(int) == 1).astype(float),
     lambda p: (p["stock_th_fade_flag"].to_numpy(int) == 1)),
]


def _build_bare_curve(ctx: dict[str, Any], sid: str, max_w: float, base_ev: dict[str, Any]) -> list[dict[str, Any]]:
    step = 2.5 if sid == "s_1to2" else (1.0 if max_w >= 10.0 else 0.5)
    offs = [0.0] + [-round(step * k, 2) for k in range(1, int(round(max_w / step)) + 3)]
    out = []
    for off in offs:
        df_b = build_single_leg_df(ctx, sid, thr_off=off)
        ev = eval_single_leg_variant(ctx, sid, df_b, base_eval=base_ev)
        m = ev["metrics"]
        out.append({
            "strategy": sid, "thr_off": off, "long_n": m["long_n"], "pool_n": len(ev["pool_keys"]),
            "long_wr%": m["long_wr%"], "long_pool_dew%": m["long_pool_dew%"],
            "long_80x": m["long_80x"], "long_mdd%": m["long_mdd%"],
            "dense_n": m["dense_n"], "dense_wr%": m["dense_wr%"], "dense_80x": m["dense_80x"],
        })
    return out


def _match_bare_t9(bare_rows: list[dict[str, Any]], target_n: int, target_pool_n: int) -> dict[str, Any]:
    cands = [r for r in bare_rows if r["thr_off"] < 0]
    if not cands:
        return {}
    # Match exact executed count first, else closest executed count >= target_n, else pool_n match
    best = min(cands, key=lambda r: (abs(r["long_n"] - target_n), abs(r["pool_n"] - target_pool_n), abs(r["thr_off"])))
    return best


def _fmt_trades(ks: list[tuple[str, str]], kmap: dict[tuple[str, str], tuple[str, float]]) -> str:
    if not ks:
        return ""
    if len(ks) <= 15:
        return "; ".join(f"{bd}:{c6}({kmap[(bd,c6)][0]}:{kmap[(bd,c6)][1]*100:+.2f}%)" for bd, c6 in ks)
    s_ks = sorted(ks, key=lambda k: kmap[k][1], reverse=True)
    top3 = "; ".join(f"{bd}:{c6}({kmap[(bd,c6)][0]}:{kmap[(bd,c6)][1]*100:+.2f}%)" for bd, c6 in s_ks[:3])
    bot3 = "; ".join(f"{bd}:{c6}({kmap[(bd,c6)][0]}:{kmap[(bd,c6)][1]*100:+.2f}%)" for bd, c6 in s_ks[-3:])
    return f"[n={len(ks)}] TOP3[{top3}] | BOT3[{bot3}]"


def _make_joint_hook(sid: str, delta_fn: Any, mask_fn: Any, pit: dict[str, pd.DataFrame]) -> dict[str, Any]:
    if sid == "s_1to2":
        return _s12_mod(delta_fn, mask_fn)
    if sid == "s_2to3":
        return _s23_mod(delta_fn, mask_fn)
    if sid == "s_3to4":
        return _s34_mod(delta_fn, mask_fn)
    if sid == "s_4to5":
        return _s45_mod(delta_fn, mask_fn)
    if sid == "s_high":
        return _sh_mod(delta_fn, mask_fn)
    if sid == "s_20cm_l4_v11":
        return _l4_f061_hook(delta_fn, mask_fn)
    if sid == "s_20cm_l2_inst":
        return _l2_mod(delta_fn, mask_fn)
    if sid == "s_20cm_l1_lowopen":
        return _l1_mod(delta_fn, mask_fn)
    raise ValueError(sid)


def _run_gate5_check(ctx: dict[str, Any], b3_f061: pd.DataFrame, rb3_f061: dict, tag: str, hooks: dict[str, Any]) -> dict[str, Any]:
    use_h = dict(hooks)
    if "l4" not in use_h:
        use_h.update(_l4_f061_hook())
    base = ctx["base"]
    rp = base["raw_pit"]
    _, v3 = assemble_with_hooks(ctx, use_h)
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    mm3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", LONG_HI)
    ml = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], LONG_LO, LONG_HI)
    md = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], DENSE_LO, DENSE_HI)
    lk3 = jwe._strip_luck_joint(base["assets"], b3_f061, rb3_f061["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    return {
        "tag": tag, "m3_n": mm3["n"], "m3_80x": mm3["nav_80x"], "m3_stCasc_80x": lk3["stripCasc_80x"], "m3_stTop1_80x": lk3["stripTop1_80x"], "m3_mdd%": mm3["mdd%"],
        "long_n": ml["n"], "long_wr%": ml["wr%"], "long_80x": ml["nav_80x"], "long_mdd%": ml["mdd%"], "long_ex300_x": ml["geo_ex300_x"],
        "dense_n": md["n"], "dense_wr%": md["wr%"], "dense_80x": md["nav_80x"], "dense_mdd%": md["mdd%"],
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_swap": lk3["swap_n"], "m3_casc": lk3["casc_n"],
    }


def main() -> None:
    t0 = time.time()
    tgb = load_tgb_bundle()
    ctx = init_s45_context()
    ctx["tgb_pit"] = attach_tgb_to_ctx_pit(ctx, tgb)
    ctx["pit"] = ctx["tgb_pit"]

    inj_rows: list[dict[str, Any]] = []
    anat_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    bare_all_rows: list[dict[str, Any]] = []
    cand_joint_hooks: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    for sid, thr0, w_list in STRAT_LADDERS:
        df_base = build_single_leg_df(ctx, sid)
        base_ev = eval_single_leg_variant(ctx, sid, df_base, base_eval=None)
        bm = base_ev["metrics"]
        inj_rows.append({"strategy": sid, "factor": "00_BASE", "family": "BASE", "rung": "BASE", "weight": 0.0, **bm,
                         "d_long_80x": 1.0, "d_dense_80x": 1.0, "T1_add_bad": False, "T2_flag": "", "T3_drop_pos": False, "T9_fail": False,
                         "bare_thr_off": 0.0, "bare_long_n": bm["long_n"], "bare_long_80x": bm["long_80x"], "bare_dense_80x": bm["dense_80x"]})
        bare_rows = _build_bare_curve(ctx, sid, max(w_list), base_ev)
        bare_all_rows.extend(bare_rows)

        for fid, fam, kind, base_fn, veto_fn in FACTOR_SPECS:
            fam_runs: list[tuple[str, float, Any, Any, dict[str, Any]]] = []
            for w in w_list:
                dfn = (lambda p, _f=base_fn, _w=w: _f(p) * _w)
                df_v = build_single_leg_df(ctx, sid, delta_fn=dfn)
                ev = eval_single_leg_variant(ctx, sid, df_v, base_eval=base_ev)
                fam_runs.append((f"{w:+.0f}", w, dfn, None, ev))
            # VETO rung (drops rows where veto_fn == True)
            mfn_v = (lambda p, _vf=veto_fn: ~_vf(p))
            df_veto = build_single_leg_df(ctx, sid, mask_fn=mfn_v)
            ev_veto = eval_single_leg_variant(ctx, sid, df_veto, base_eval=base_ev)
            fam_runs.append(("VETO", -999.0, None, mfn_v, ev_veto))

            # Check T2 bidirectional both-up & ladder reversal across this (sid, fid)
            pos_up = any(w > 0 and ev["metrics"]["long_80x"] > bm["long_80x"] + 1e-6 for _, w, _, _, ev in fam_runs if w != -999.0)
            neg_up = any((w < 0) and ev["metrics"]["long_80x"] > bm["long_80x"] + 1e-6 for _, w, _, _, ev in fam_runs)
            t2_bidir = pos_up and neg_up
            neg_ls = [ev["metrics"]["long_80x"] - bm["long_80x"] for _, w, _, _, ev in fam_runs if -900 < w < 0]
            pos_ls = [ev["metrics"]["long_80x"] - bm["long_80x"] for _, w, _, _, ev in fam_runs if w > 0]
            t2_rev = (any(x < -1e-6 for x in neg_ls) and any(x > 1e-6 for x in neg_ls)) or (any(x < -1e-6 for x in pos_ls) and any(x > 1e-6 for x in pos_ls))
            t2_lbl = "|".join([x for x, f in [("T2_BIDIR", t2_bidir), ("T2_REV", t2_rev)] if f])

            for rung_lbl, w, dfn, mfn, ev in fam_runs:
                m = ev["metrics"]
                if (m["add_n"] + m["drop_n"]) == 0 and (m["pool_add_n"] + m["pool_drop_n"]) == 0:
                    continue
                t1_bad = bool(m["add_n"] > 0 and ((pd.notna(m["add_avg%"]) and m["add_avg%"] <= 0.0) or (pd.notna(m["add_wr%"]) and m["add_wr%"] < bm["long_wr%"] - 2.0) or (m["dense_add_n"] > 0 and pd.notna(m["dense_add_avg%"]) and m["dense_add_avg%"] <= 0.0)))
                t3_bad = bool(m["drop_n"] > 0 and pd.notna(m["drop_avg%"]) and m["drop_avg%"] > 0.0)
                bare_match = _match_bare_t9(bare_rows, m["long_n"], len(ev["pool_keys"])) if (w > 0 and m["long_80x"] > bm["long_80x"]) else {}
                t9_fail = bool(bare_match and (m["long_80x"] <= bare_match["long_80x"] or (m["dense_80x"] < bm["dense_80x"] and m["dense_80x"] <= bare_match["dense_80x"])))

                inj_rows.append({
                    "strategy": sid, "factor": fid, "family": fam, "rung": rung_lbl, "weight": w, **m,
                    "d_long_80x": round(m["long_80x"] / max(bm["long_80x"], 1e-6), 4),
                    "d_dense_80x": round(m["dense_80x"] / max(bm["dense_80x"], 1e-6), 4),
                    "T1_add_bad": t1_bad, "T2_flag": t2_lbl, "T3_drop_pos": t3_bad, "T9_fail": t9_fail,
                    "bare_thr_off": bare_match.get("thr_off", np.nan), "bare_long_n": bare_match.get("long_n", np.nan),
                    "bare_long_80x": bare_match.get("long_80x", np.nan), "bare_dense_80x": bare_match.get("dense_80x", np.nan),
                })
                if (m["add_n"] + m["drop_n"]) > 0:
                    anat_rows.append({
                        "strategy": sid, "factor": fid, "rung": rung_lbl,
                        "add_n": m["add_n"], "add_wr%": m["add_wr%"], "add_avg%": m["add_avg%"], "add_bl7%": m["add_bl7%"],
                        "dense_add_n": m["dense_add_n"], "dense_add_wr%": m["dense_add_wr%"], "dense_add_avg%": m["dense_add_avg%"],
                        "add_trades": _fmt_trades(ev["add_ks"], ev["v_keys"]),
                        "drop_n": m["drop_n"], "drop_wr%": m["drop_wr%"], "drop_avg%": m["drop_avg%"], "drop_bl7%": m["drop_bl7%"],
                        "dense_drop_n": m["dense_drop_n"], "dense_drop_wr%": m["dense_drop_wr%"], "dense_drop_avg%": m["dense_drop_avg%"],
                        "drop_trades": _fmt_trades(ev["drop_ks"], base_ev["v_keys"]),
                        "T1_add_bad": t1_bad, "T2_flag": t2_lbl, "T3_drop_pos": t3_bad, "T9_fail": t9_fail,
                    })
                    casc_s = set(ev["casc_ks"])
                    for kind_lbl, ks_l, km_l in [("ADD", ev["add_ks"], ev["v_keys"]), ("DROP", ev["drop_ks"], base_ev["v_keys"])]:
                        for bd, c6 in ks_l:
                            trade_rows.append({
                                "strategy": sid, "factor": fid, "rung": rung_lbl, "kind": kind_lbl,
                                "buy_date": bd, "code6": c6, "name": km_l[(bd, c6)][0],
                                "ret80%": round(km_l[(bd, c6)][1] * 100.0, 2),
                                "in_dense": DENSE_LO <= bd <= DENSE_HI, "is_casc": (bd, c6) in casc_s,
                            })
                # Collect clean or top-improving single-leg candidates for Gate 5 joint check
                if (m["add_n"] + m["drop_n"]) >= 2 and (m["long_80x"] > bm["long_80x"] * 1.01) and (m["dense_80x"] >= bm["dense_80x"] * 0.99):
                    cand_joint_hooks.append((f"{sid}__{fid}__{rung_lbl}", _make_joint_hook(sid, dfn, mfn, ctx["tgb_pit"]), m))

    inj_df = pd.DataFrame(inj_rows)
    anat_df = pd.DataFrame(anat_rows)
    tr_df = pd.DataFrame(trade_rows)
    bare_df = pd.DataFrame(bare_all_rows)
    inj_df.to_csv(OUT_DIR / "gate23_true_injection.csv", index=False)
    anat_df.to_csv(OUT_DIR / "gate23_marginal_anatomy.csv", index=False)
    tr_df.to_csv(OUT_DIR / "gate23_marginal_trades.csv", index=False)
    bare_df.to_csv(OUT_DIR / "gate23_t9_bare_compare.csv", index=False)

    # Gate 5 full-portfolio check on clean/promising single-leg variants (cap top 12 by d_long_80x)
    base_raw = ctx["base"]
    rp = base_raw["raw_pit"]
    _, b3_f061 = assemble_with_hooks(ctx, _l4_f061_hook())
    rk3 = jwc.make_joint_rank_key(base_raw["pm_l"], base_raw["sp_l"], "arch_a")
    rb3_f061 = fe.run_daybyday_forward_mirror(base_raw["assets"], b3_f061, rk3, base_raw["cal_l"], base_raw["prev_all"], rp["hs300_map"], "080", zdjk_fn=base_raw["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    g5_rows = [_run_gate5_check(ctx, b3_f061, rb3_f061, "00_BASE_S45_F061", {})]
    seen_tags = set()
    cand_sorted = sorted(cand_joint_hooks, key=lambda x: x[2]["long_80x"] * x[2]["dense_80x"], reverse=True)
    for tag, hks, _ in cand_sorted[:12]:
        if tag in seen_tags:
            continue
        seen_tags.add(tag)
        g5_rows.append(_run_gate5_check(ctx, b3_f061, rb3_f061, tag, hks))
    g5_df = pd.DataFrame(g5_rows)
    g5_df.to_csv(OUT_DIR / "gate5_joint_check.csv", index=False)

    print(f"Task 2 DONE in {time.time()-t0:.1f}s | inj={len(inj_df)} | anat={len(anat_df)} | g5={len(g5_df)}")
    if not g5_df.empty:
        print(g5_df.to_string(index=False))


if __name__ == "__main__":
    main()
