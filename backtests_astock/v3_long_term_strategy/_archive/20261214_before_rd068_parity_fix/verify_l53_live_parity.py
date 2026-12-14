#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verify 100% mathematical parity between live L5.3 (L53_POL_HYB) and RD067 offline truth."""
from __future__ import annotations

import importlib.util
import resource
import sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 violation"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
SYN_PY = ROOT / "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214/04_l60_synthesizer.py"
sys.path.insert(0, str(V3_DIR))

import l41_live_engine as l41
import l46_rules as l46
import l48_attention_rules as l48
import l53_track_guard as l53


def _load_offline_l53_pol_hyb() -> tuple[dict[str, list[tuple[str, float, str]]], list[str], list[str]]:
    sp = importlib.util.spec_from_file_location("syn04", SYN_PY)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    d = mod.build_l52_l53_and_pol_hybrid(cutoff="2026-12-02")
    df, b52, sc52, sc53, sc53h = d["df"], d["b52"], d["sc52"], d["sc53"], d["sc53_pol_hyb"]
    br, ct = b52["br"], d["core_tier"]
    df = df.copy()
    df["sc52"], df["sc53"], df["sc53h"], df["br"], df["ct"] = sc52, sc53, sc53h, br, ct
    df["d_str"] = df["date"].astype(str).str[:10]
    veto_dates = sorted(df.loc[(df["sc52"] >= 95.0) & (df["sc53"] < 95.0) & (df["d_str"] >= "2025-01-01"), "d_str"].unique().tolist())
    t4_dates = sorted(df.loc[(df["br"] == "POL") & (df["sc53"] >= 95.0) & (df["ct"] == "T4_边缘观察") & (df["d_str"] >= "2025-01-01"), "d_str"].unique().tolist())
    truth: dict[str, dict[str, tuple[float, float, str, str]]] = {}
    for dt in sorted(set(veto_dates + t4_dates + ["2026-04-02", "2026-11-27"])):
        sub = df[(df["d_str"] == dt) & ((df["sc52"] >= 95.0) | (df["sc53h"] >= 95.0))]
        truth[dt] = {str(r.code6).zfill(6): (float(r.sc52), float(r.sc53h), str(r.br), str(r.ct)) for r in sub.itertuples(index=False)}
    return truth, veto_dates, t4_dates


def main() -> None:
    truth, veto_dates, t4_dates = _load_offline_l53_pol_hyb()
    pick_dates = sorted(set(veto_dates[-4:] + t4_dates[-4:] + ["2026-11-27"]))
    print(f"[OFFLINE] veto_dates(25-26)={len(veto_dates)}, pol_t4_dates(25-26)={len(t4_dates)}, testing {len(pick_dates)} dates: {pick_dates}")
    env = l41.build_l41_env(as_of_date="2026-12-02", eval_dates=pick_dates, allow_live_fetch=False)
    aux = l46.build_l46_aux_ctx(env, "2026-12-02")
    l48_ctx = l48.build_l48_ctx("2026-12-02")
    l53_ctx = l53.build_l53_ctx("2026-12-02", use_live_master_from="2026-12-14")

    all_ok, n_veto_hit, n_t4_hit, max_delta_err = True, 0, 0, 0.0
    print("\nDate       | Veto | T4Pen | Live L5.3 Top1             | Offline L5.3 Top1          | DeltaErr | Match")
    print("-" * 105)
    for dt in pick_dates:
        res52 = l46.score_l46_date(env, dt, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L52_SPEC, overlay_pq=None, l48_ctx=l48_ctx)
        res53 = l46.score_l46_date(env, dt, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L53_SPEC, overlay_pq=None, l48_ctx=l48_ctx, l53_ctx=l53_ctx)
        m53 = res53.get("l53_meta") or {}
        if m53.get("nonpol_miss2_veto"):
            n_veto_hit += 1
        n_t4_hit += len(m53.get("pol_t4_penalized") or [])
        lp52 = {str(r["code"]).zfill(6): float(r["score"]) for r in res52["passed"]}
        lp53 = {str(r["code"]).zfill(6): float(r["score"]) for r in res53["passed"]}
        bt_d = truth[dt]
        bt_p = sorted([(c, v[1], v[2]) for c, v in bt_d.items() if v[1] >= 95.0], key=lambda x: (-x[1], x[0]))
        lp_p = [(str(r["code"]).zfill(6), float(r["score"]), str(r["branch"])) for r in res53["passed"]]
        bt_veto = (len([1 for v in bt_d.values() if v[0] >= 95.0]) > 0) and (len(bt_p) == 0)
        live_veto = bool(m53.get("nonpol_miss2_veto"))
        d_err = 0.0
        for c in (set(lp52) & set(bt_d)):
            off_sc52, off_sc53h, _, _ = bt_d[c]
            if off_sc52 >= 95.0 and off_sc53h >= 95.0 and c in lp53:
                d_err = max(d_err, abs((lp53[c] - lp52[c]) - (off_sc53h - off_sc52)))
        max_delta_err = max(max_delta_err, d_err)
        top1_eq = ([x[0] for x in lp_p[:1]] == [x[0] for x in bt_p[:1]])
        ok = (live_veto == bt_veto) and top1_eq and (d_err < 1e-4)
        all_ok = all_ok and ok
        l_top = f"{lp_p[0][0]}({lp_p[0][2]} {lp_p[0][1]:.2f})" if lp_p else "Cash"
        b_top = f"{bt_p[0][0]}({bt_p[0][2]} {bt_p[0][1]:.2f})" if bt_p else "Cash"
        print(f"{dt} |  {int(live_veto):2d}  |  {len(m53.get('pol_t4_penalized') or []):3d}  | {l_top:<26s} | {b_top:<26s} | {d_err:8.5f} | {'PASS' if ok else 'FAIL'}")
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"\nSummary: all_ok={all_ok} | veto_hits={n_veto_hit} | pol_t4_hits={n_t4_hit} | max_delta_err={max_delta_err:.6f} | Peak RSS={rss_mb:.1f} MB")
    assert all_ok and n_veto_hit >= 4 and n_t4_hit >= 5 and max_delta_err < 1e-4, f"L5.3 Parity failed"
    print("L53_POL_HYB_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
