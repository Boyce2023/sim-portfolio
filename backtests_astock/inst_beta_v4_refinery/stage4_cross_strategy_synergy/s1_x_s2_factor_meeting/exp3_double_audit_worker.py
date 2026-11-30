#!/usr/bin/env python3
"""Isolated v4_universal_double_audit worker for any UPGRADE_APPROVED direction (peak RSS < 1.65 GB)."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd

from meeting_common import OUT_DIR, SHARED_AUDIT_DIR, S2_PILLAR_DIR, WEIGHT_GRID, cs_rank01_row, rss_mb

if str(SHARED_AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_AUDIT_DIR))
import v4_universal_double_audit as uda  # noqa: E402


def _precompute_s2_wf_payload(cid: str) -> None:
    """Compute S2 WF daily return arrays in an isolated subprocess before uda.run_double_audit loads kline_hyg."""
    from exp2_helpers import load_s1_features_on_s2, setup_s2_sealed_env
    from exp2_variants import build_exp2_variant_specs, s1_in_s2_score_hook
    from exp2_wf_and_plateau import run_exp2_eval_pair
    from s2_frontier_engine import cost_pair, summarize_window

    env, ks_full, sealed = setup_s2_sealed_env()
    s1_feats = load_s1_features_on_s2(env)
    bc30, sc30 = cost_pair(30)
    w_sh = float(sealed["w_shield"])
    all_specs = build_exp2_variant_specs(sealed)
    fam_nm = {s["id"]: s["family"] for s in all_specs}[cid]
    fam_specs = [s for s in all_specs if s["family"] == fam_nm]

    runs_by_w = {}
    with s1_in_s2_score_hook(s1_feats):
        for sp in fam_specs:
            sh_c, bu_c = sp["make_cfgs"](sp["w"])
            _, _, bl = run_exp2_eval_pair(env, sh_c, bu_c, w_sh, sp["id"], ks_full, bc30, sc30)
            runs_by_w[sp["w"]] = bl["trades"]

    d_arr = np.array([str(d)[:10] for d in env.dates])
    d2i_map = {str(d): i for i, d in enumerate(d_arr)}
    need_tks = set()
    for tw in runs_by_w.values():
        need_tks |= set(tw["ticker"].astype(str))
    by_tk_s2 = {
        str(env.tickers[j]): {"d": d_arr, "d_to_i": d2i_map, "adj_open": env.ao[:, j], "adj_close": env.ac_ff[:, j]}
        for j in range(env.N) if str(env.tickers[j]) in need_tks
    }

    is_fit = {}
    eval_by_wy = {}
    for sp in fam_specs:
        w = sp["w"]
        tw = runs_by_w[w]
        is_fit[str(w)] = {}
        eval_by_wy[str(w)] = {}
        for yr in range(2019, 2027):
            wm = summarize_window(env, {"trades": tw}, "2016-01-04", f"{yr - 1}-12-31", bc30, sc30)
            is_fit[str(w)][str(yr - 1)] = {"wr": float(wm.get("wr") or 0.0), "ret": float(wm.get("ret") or -1e9)}
            sub = tw[(tw["entry_date"].astype(str) >= f"{yr}-01-01") & (tw["entry_date"].astype(str) <= f"{yr}-12-31")].copy()
            mtm = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, sub, by_tk_s2, bc30, sc30)
            idx = np.flatnonzero((d_arr >= f"{yr}-01-01") & (d_arr <= f"{yr}-12-31"))
            nav_y = mtm["nav"].to_numpy()[idx]
            c_y = env.csi300_close[idx]
            dr = np.zeros(len(idx), dtype=np.float64)
            cr = np.zeros(len(idx), dtype=np.float64)
            dr[1:] = nav_y[1:] / np.maximum(nav_y[:-1], 1e-12) - 1.0
            cr[1:] = c_y[1:] / np.maximum(c_y[:-1], 1e-12) - 1.0
            wr = round(float((sub["ret"] > 0).mean() * 100.0), 1) if len(sub) else 100.0
            eval_by_wy[str(w)][str(yr)] = {"daily_ret": dr.tolist(), "csi300_ret": cr.tolist(), "n_trades": int(len(sub)), "wr_pct": wr}

    payload = {"weights": [str(sp["w"]) for sp in fam_specs], "is_fit": is_fit, "eval_by_wy": eval_by_wy, "pre_rss_mb": rss_mb()}
    (OUT_DIR / "_tmp_s2_wf_precomp.json").write_text(json.dumps(payload))
    print(f"[S2 WF Precomp] RSS={rss_mb()} MB", flush=True)


def audit_s1_upgrade() -> dict:
    exp1 = json.loads((OUT_DIR / "_exp1_results.json").read_text())
    cid = exp1["approved_id"]
    tr_df = pd.read_csv(OUT_DIR / "s1_upgraded_trades_10y.csv")
    nav_df = pd.read_parquet(OUT_DIR / "s1_upgraded_daily_nav.parquet")
    plat = exp1["plateau"][cid]["points"]
    grid_df = pd.DataFrame([
        {
            "param_name": f"w_s2_pm_fund={p['w']} (mult={p['mult']})",
            "ret_pct": p["ret_10y"],
            "wr_pct": p["wr"],
            "oos_excess": p["oos24"],
            "pass": bool(p["beats_sealed_10y"] and p["beats_sealed_oos"]),
        }
        for p in plat
    ])

    # Run WF precomputation cleanly? S1 peak RSS with uda was ALREADY 1417.5 MB (< 1.5 GB)! Keep exact inline WF
    from exp1_helpers import setup_s1_sealed_env, sim_burst_with_hook, LazyRowFactor
    import supp_engine as se
    import s1_v41_audit_helpers as H

    env, by_tk, _, shc, buc = setup_s1_sealed_env()
    sh30, _, _ = H.sim_dual(env, shc, buc, 30)
    pm_mm = np.load(S2_PILLAR_DIR / "pm_fund.npy", mmap_mode="r")
    pm_lazy = LazyRowFactor(lambda t: cs_rank01_row(pm_mm[t].astype(np.float32), env.is_non_bj & (~env.is_st[t]) & (env.dl[t] >= 60) & (env.amt20_yi[t] >= 2.0)))

    runs_by_w = {}
    for w in WEIGHT_GRID:
        def _hk(t, arch, idx, vals, ww=w):
            if len(idx) == 0:
                return idx, vals
            nv = vals + ww * pm_lazy[t, idx].astype(np.float64)
            o = np.argsort(-nv, kind="mergesort")
            return idx[o].astype(np.int32), nv[o].astype(np.float64)
        _, bl = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=_hk)
        tw = bl["trades"].copy()
        tw["year_int"] = tw["year"].astype(int)
        runs_by_w[w] = tw

    bc30, sc30 = se._cost_pair(30)
    dates_s = np.array([str(d)[:10] for d in env.dates])

    def _fit_fn(end_yr: int, ctx: dict) -> dict:
        best_w, best_sc = 0.15, -1e9
        for w, tw in runs_by_w.items():
            gk = H.gk_summary(env, by_tk, tw[tw["year_int"] <= end_yr], 30, d_end=f"{end_yr}-12-31")["10Y"]
            if (gk.get("wr_pct") or 0.0) >= 88.0:
                sc = float(gk.get("ret_pct") or 0.0) * 0.7 + float(gk.get("calmar") or 0.0) * 100.0
                if sc > best_sc:
                    best_sc, best_w = sc, w
        return {"w": best_w}

    def _eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        tw = runs_by_w[params["w"]]
        sub = tw[tw["year_int"] == yr].copy()
        sub["config_id"] = cid
        mtm = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, sub, by_tk, bc30, sc30)
        idx = np.flatnonzero((dates_s >= f"{yr}-01-01") & (dates_s <= f"{yr}-12-31"))
        nav_y = mtm["nav"].to_numpy()[idx]
        c_y = env.csi300_close[idx]
        dr = np.zeros(len(idx), dtype=np.float64)
        cr = np.zeros(len(idx), dtype=np.float64)
        dr[1:] = nav_y[1:] / np.maximum(nav_y[:-1], 1e-12) - 1.0
        cr[1:] = c_y[1:] / np.maximum(c_y[:-1], 1e-12) - 1.0
        wr = round(float((sub["ret"] > 0).mean() * 100.0), 1) if len(sub) else 100.0
        return {"daily_ret": dr, "csi300_ret": cr, "n_trades": int(len(sub)), "wr_pct": wr}

    res = uda.run_double_audit(
        trades_df=tr_df, config_id=cid, daily_nav_df=nav_df, param_grid_df=grid_df,
        wf_spec={"years": list(range(2020, 2027)), "fit_fn": _fit_fn, "eval_fn": _eval_fn},
        trunc_proof_json=OUT_DIR / "_trunc_exp1.json", base_bps=30, strategy_scope="S1",
        run_kill_switch_check=True, out_json=OUT_DIR / "_exp1_double_audit.json",
    )
    res["worker_peak_rss_mb"] = rss_mb()
    return res


def audit_s2_upgrade() -> dict:
    exp2 = json.loads((OUT_DIR / "_exp2_results.json").read_text())
    cid = exp2["approved_id"]
    subprocess.run([sys.executable, __file__, "precomp_s2", cid], check=True)
    wf_p = json.loads((OUT_DIR / "_tmp_s2_wf_precomp.json").read_text())

    tr_df = pd.read_csv(OUT_DIR / "s2_upgraded_trades_10y.csv")
    nav_df = pd.read_parquet(OUT_DIR / "s2_upgraded_daily_nav.parquet")
    plat = exp2["plateau"][cid]["points"]
    wr_val = [r["wr_10y_pct"] for r in exp2["ablation_rows"] if r["config_id"] == cid][0]
    grid_df = pd.DataFrame([
        {"param_name": f"w={p['w']} (mult={p['mult']})", "ret_pct": p["ret_10y"], "wr_pct": wr_val, "oos_excess": p["oos24"], "pass": bool(p["beats_sealed_10y"] and p["beats_sealed_oos"])}
        for p in plat
    ])

    def _fit_fn(end_yr: int, ctx: dict) -> dict:
        best_w, best_sc = wf_p["weights"][0], -1e12
        for ws in wf_p["weights"]:
            m = wf_p["is_fit"][ws][str(end_yr)]
            if m["wr"] >= 55.0 and m["ret"] > best_sc:
                best_sc, best_w = m["ret"], ws
        return {"w": best_w}

    def _eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        d = wf_p["eval_by_wy"][params["w"]][str(yr)]
        return {"daily_ret": np.asarray(d["daily_ret"], dtype=np.float64), "csi300_ret": np.asarray(d["csi300_ret"], dtype=np.float64), "n_trades": d["n_trades"], "wr_pct": d["wr_pct"]}

    res = uda.run_double_audit(
        trades_df=tr_df, config_id=cid, daily_nav_df=nav_df, param_grid_df=grid_df,
        wf_spec={"years": list(range(2019, 2027)), "fit_fn": _fit_fn, "eval_fn": _eval_fn},
        trunc_proof_json=OUT_DIR / "_trunc_exp2.json", base_bps=30, strategy_scope="S2",
        run_kill_switch_check=True, out_json=OUT_DIR / "_exp2_double_audit.json",
    )
    res["worker_peak_rss_mb"] = max(rss_mb(), float(wf_p.get("pre_rss_mb", 0.0)))
    (OUT_DIR / "_tmp_s2_wf_precomp.json").unlink(missing_ok=True)
    return res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "s1"
    if which == "precomp_s2":
        _precompute_s2_wf_payload(sys.argv[2])
    else:
        r = audit_s1_upgrade() if which == "s1" else audit_s2_upgrade()
        print(f"[DoubleAudit {which}] verdict={r['overall_verdict']} blocks={r['block_reasons']} warns={r['warn_reasons']} RSS={r['worker_peak_rss_mb']} MB", flush=True)
