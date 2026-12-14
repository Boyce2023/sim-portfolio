#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_era_g5_hooks.py — Exact S4.5+F061 Gate 5 hook builder, PIT feature hub & 5-seg + stripCasc evaluator."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
INJ_DIR = CUR.parent / "injector"
LINE23 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace")
OLD_T3 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone")
for _p in (CUR, INJ_DIR, LINE23, OLD_T3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _era_common as ec  # noqa: E402
import _era_gate5_lib as eg5  # noqa: E402
from _era_feature_hub import EraFeatureHub  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks  # noqa: E402
from run_partA_gate5 import _l4_f061_hook  # noqa: E402
from step2_line2_injection import _l1_mod, _s23_mod, _s34_mod  # noqa: E402
from step4_anti_overfit_audit import _run_code_strip  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def load_injector_specs() -> dict[str, dict[str, Any]]:
    """Load exact candidate specs + locked <=2024-12-31 PIT quantiles from injector JSON."""
    raw = json.loads((INJ_DIR / "era_injector_results.json").read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for r in raw["top_candidates"]:
        out[str(r["rank_id"])] = {
            "rank_id": str(r["rank_id"]), "cid": str(r["cid"]),
            "strategy": str(r["strategy"]), "mechanism": str(r["mechanism"]),
            "origin": str(r["origin"]), "source": str(r["source"]),
            "col": str(r["col"]), "mode": str(r["mode"]), "w": float(r["w"]),
            "is_bin": str(r["col"]) in ("sw_match_kpl", "abn_neg_eco"),
            "label": str(r.get("label", "")),
            "q_stats": dict(r["q_stats_21_24"]),
        }
    return out


def build_g5_hub(state: dict[str, Any]) -> tuple[EraFeatureHub, dict[str, float]]:
    """Build unified EraFeatureHub covering every (buy_date, sig_date, code6) in S4.5 ctx['pit']."""
    pit = state["ctx"]["pit"]
    buy_keys: set[tuple[str, str]] = set()
    sig_keys: set[tuple[str, str]] = set()
    for k in ("23h", "23t", "34", "21", "25"):
        df = pit[k]
        bds = df["buy_date"].astype(str).str[:10].to_numpy()
        sds = df["sig_date"].astype(str).str[:10].to_numpy()
        c6s = df["code6"].astype(str).str.zfill(6).to_numpy()
        buy_keys.update(zip(bds, c6s))
        sig_keys.update(zip(sds, c6s))
    hub = EraFeatureHub(buy_keys, sig_keys)
    mkt_amt_yi = ec.load_mkt_amt_map()
    return hub, mkt_amt_yi


def _eval_spec_on_pit(
    spec: dict[str, Any], psub: pd.DataFrame, hub: EraFeatureHub,
    mkt_amt_yi: dict[str, float], track: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply exact locked <=2024-12-31 PIT rule + regime switch to a ctx['pit'] slice."""
    dts_b = psub["buy_date"].astype(str).str[:10].to_numpy(dtype="<U10")
    dts_s = psub["sig_date"].astype(str).str[:10].to_numpy(dtype="<U10")
    c6s = psub["code6"].astype(str).str.zfill(6).to_numpy()
    v = hub.get_vector(spec["source"], spec["col"], dts_b, dts_s, c6s)
    fin = np.isfinite(v)
    qs = spec["q_stats"]
    q10, q25, q90 = float(qs["q10"]), float(qs["q25"]), float(qs["q90"])
    is_bin = bool(spec["is_bin"])
    if is_bin:
        s_pos = np.where(fin, v, 0.0)
        low_tail = fin & (v <= 0.5)
    elif q90 - q10 < 1e-9:
        s_pos = np.where(fin & (v > q10), 1.0, 0.0)
        low_tail = (~fin) | (v <= q25)
    else:
        s_pos = np.where(fin, np.clip((v - q10) / (q90 - q10), 0.0, 1.0), 0.0)
        low_tail = (~fin) | (v <= q25)
    high_tail = (s_pos >= 0.75) if not is_bin else (s_pos > 0.5)
    mode, w = spec["mode"], float(spec["w"])
    if mode == "PEN_LOW":
        dlt, km = np.where(low_tail, w, 0.0), None
    elif mode == "PEN_HIGH":
        dlt, km = np.where(high_tail, w, 0.0), None
    elif mode in ("REV", "POS"):
        dlt, km = s_pos * w, None
    elif mode == "VETO_HIGH":
        dlt, km = np.zeros(len(v), dtype=float), ~high_tail
    elif mode == "VETO_NZ":
        dlt, km = np.zeros(len(v), dtype=float), ~(fin & (np.abs(v) > 1e-6))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    amt_t1 = np.array([mkt_amt_yi.get(d, np.nan) for d in dts_s], dtype=float)
    return ec.apply_regime_switch(dlt, km, dts_b, amt_t1, track)


def build_combined_hooks(
    specs: list[dict[str, Any]], hub: EraFeatureHub, mkt_amt_yi: dict[str, float], track: str,
) -> dict[str, Any]:
    """Combine one or more candidate specs into S4.5+F061 Gate 5 hooks (always preserving L4 F061)."""
    by_leg: dict[str, list[dict[str, Any]]] = {"2to3": [], "3to4_S45": [], "L4_F061_S45": [], "L1": []}
    for sp in specs:
        by_leg[sp["strategy"]].append(sp)

    def _mk_fns(leg_specs: list[dict[str, Any]]):
        def _dfn(psub: pd.DataFrame) -> np.ndarray:
            tot = np.zeros(len(psub), dtype=float)
            for sp in leg_specs:
                d, _ = _eval_spec_on_pit(sp, psub, hub, mkt_amt_yi, track)
                tot += d
            return tot
        def _mfn(psub: pd.DataFrame) -> np.ndarray:
            km = np.ones(len(psub), dtype=bool)
            for sp in leg_specs:
                _, m = _eval_spec_on_pit(sp, psub, hub, mkt_amt_yi, track)
                if m is not None:
                    km &= m
            return km
        return _dfn, _mfn

    hooks: dict[str, Any] = {}
    if by_leg["2to3"]:
        d, m = _mk_fns(by_leg["2to3"])
        hooks.update(_s23_mod(d, m))
    if by_leg["3to4_S45"]:
        d, m = _mk_fns(by_leg["3to4_S45"])
        hooks.update(_s34_mod(d, m))
    if by_leg["L4_F061_S45"]:
        d, m = _mk_fns(by_leg["L4_F061_S45"])
        hooks.update(_l4_f061_hook(delta_fn=d, mask_fn=m))
    else:
        hooks.update(_l4_f061_hook())
    if by_leg["L1"]:
        d, m = _mk_fns(by_leg["L1"])
        hooks.update(_l1_mod(d, m))
    return hooks


def _strip_casc_and_top1(
    state: dict[str, Any], v2: pd.DataFrame, v3: pd.DataFrame,
    r2: dict[str, Any], r3: dict[str, Any], lk2: dict[str, Any], lk3: dict[str, Any],
) -> dict[str, float]:
    """Compute exact code-level stripCasc across 5 segments + stripTop1 (best ADD or worst DROP)."""
    base, rp = state["ctx"]["base"], state["ctx"]["base"]["raw_pit"]
    hi_l = state["hi_l"]
    rk2, rk3 = state["rk2"], state["rk3"]
    out: dict[str, float] = {}

    def _run_blk(vdf, rk, cal, az, u6, blk):
        if not blk:
            return None
        bset = set(blk)
        m = pd.Series(list(zip(vdf["buy_date"].astype(str).str[:10], vdf["code6"].astype(str).str.zfill(6)))).isin(bset).to_numpy(bool)
        return fe.run_daybyday_forward_mirror(
            base["assets"], vdf[~m], rk, cal, base["prev_all"], rp["hs300_map"], "080",
            zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=az, apply_u6_5ban_amt=u6,
            mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
        )

    def _nav(rr, lo, hi):
        return round(float(fe.calc_full_d15_metrics(rr["dr"], rr["dr"], rr["c300"], rr["tdf"], rr["cal"], lo, hi)["nav_80x"]), 2)

    # StripCasc on M2 & M3
    c2_blk = [(str(k[0])[:10], str(k[2]).zfill(6)) for k in lk2["cascs"]]
    c3_blk = [(str(k[0])[:10], str(k[2]).zfill(6)) for k in lk3["cascs"]]
    rc2 = _run_blk(v2, rk2, base["cal_h"], False, False, c2_blk) or r2
    rc3 = _run_blk(v3, rk3, base["cal_l"], True, True, c3_blk) or r3
    for nm, rr, lo, hi in [
        ("P1a_stCasc", rc2, "2021-11-16", "2024-09-23"), ("P1b_stCasc", rc2, "2024-09-24", "2024-12-31"),
        ("M2_stCasc", rc2, "2021-11-16", "2024-12-31"), ("P2_25_stCasc", rc3, "2025-02-13", "2025-12-31"),
        ("P3_26_stCasc", rc3, "2026-01-01", hi_l), ("P4_26H2_stCasc", rc3, "2026-07-01", hi_l),
        ("M3_stCasc", rc3, "2025-02-13", hi_l),
    ]:
        out[nm] = _nav(rr, lo, hi)

    # StripTop1 marginal luck (worst-case of removing #1 best ADD OR putting back #1 worst DROP)
    for tag, r_ep, vdf, lk, rk, cal, az, u6, lo, hi in [
        ("M2", r2, v2, lk2, rk2, base["cal_h"], False, False, "2021-11-16", "2024-12-31"),
        ("M3", r3, v3, lk3, rk3, base["cal_l"], True, True, "2025-02-13", hi_l),
        ("P2_25", r3, v3, lk3, rk3, base["cal_l"], True, True, "2025-02-13", "2025-12-31"),
        ("P3_26", r3, v3, lk3, rk3, base["cal_l"], True, True, "2026-01-01", hi_l),
    ]:
        base_n = _nav(r_ep, lo, hi)
        adds = [k for k in lk["ad_list"] if lo <= str(k[0])[:10] <= hi and lk["v_keys"][k][1] > 0]
        drops = [k for k in lk["dr_list"] if lo <= str(k[0])[:10] <= hi and lk["b_keys"][k][1] < 0]
        cand_vals = [base_n]
        if adds:
            best_a = max(adds, key=lambda x: lk["v_keys"][x][1])
            ra = _run_blk(vdf, rk, cal, az, u6, [(str(best_a[0])[:10], str(best_a[2]).zfill(6))])
            if ra is not None:
                cand_vals.append(_nav(ra, lo, hi))
        if drops:
            worst_d = min(drops, key=lambda x: lk["b_keys"][x][1])
            cand_vals.append(round(base_n * (1.0 + float(lk["b_keys"][worst_d][1])), 2))
        out[f"{tag}_stTop1"] = min(cand_vals)
    return out
