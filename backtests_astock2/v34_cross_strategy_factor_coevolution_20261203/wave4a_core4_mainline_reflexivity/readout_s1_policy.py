#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""readout_s1_policy.py — Physically Isolated Readout Head for S1 (Policy).

STRICT VAULT SEAL: R1-R9 runs ONLY on IS (2021-01-04..2023-12-31) & VAL_EX924 (2024-01-01..2025-06-30).
Tests:
  1) Hold-period ablation D5 / D10 / D15 / D20 vs D40 (standalone + M3 merged slot-release lift)
  2) Policy window wait-for-resonance (1..10d wait for Q1/Q2 or spiral ignition via slim_ctx)
  3) Smooth continuous Table 2 score readout (Q1/Q2, catalyst_waves_10d, reg_suppression_5d,
     spiral_break, ex10_prior, score_track4_reflex) across Layer A (<=15:00) & Layer B (Full PIT)
  4) 15-cell plateau stability gate (thr0 +- 2 x w_mult in {0.8, 1.0, 1.2})
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4_DIR = Path(__file__).resolve().parent
COEV_DIR = W4_DIR.parent
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"

for _p in (str(W4_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402
from step1_decomposition_atlas import query_daily_t2_state  # noqa: E402

FAM = "S1"
BASE_COL = "sc_C_sector_leader"
THR0 = 125.0


def build_stage_candidates() -> dict[str, dict[str, Any]]:
    """Isolated S1 Readout specs calibrated strictly from physics + IS/VAL structure."""
    # Layer A (<=15:00): uses only <=15:00 PIT features (t2_la_q1q2_nobrk, t2_bsub_ex10_prior, t2_bsub_waves10, t2_any_brk)
    layer_a_terms = [
        {"col": "t2_la_q1q2_nobrk", "kind": "bin_pos", "w": 2.0, "fill": 0.0},
        {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.02, "hi": 0.12, "w": 3.0, "fill": 0.0},
        {"col": "t2_bsub_waves10", "kind": "ramp_inv_pos", "lo": 1.0, "hi": 5.0, "w": 1.5, "fill": 2.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 3.0, "fill": 0.0},
    ]
    # Layer B (T evening / T+1 09:25 Full PIT): includes reg_suppression_5d & Full PIT Q1/Q2 + T4
    layer_b_terms = [
        {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 2.0, "fill": 0.0},
        {"col": "t2_bsub_reg5d", "kind": "ramp_neg", "lo": 0.5, "hi": 3.0, "w": 2.5, "fill": 0.0},
        {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.02, "hi": 0.12, "w": 2.5, "fill": 0.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 3.0, "fill": 0.0},
        {"col": "t2_sw2_t4", "kind": "ramp_pos", "lo": 30.0, "hi": 75.0, "w": 1.5, "fill": 50.0},
    ]
    return {
        "S1_Orig_H40": {"terms": [], "thr": 125.0, "hold_d": 40, "wait_mode": "NONE", "pit": "ORIG"},
        "S1_Orig_H20": {"terms": [], "thr": 125.0, "hold_d": 20, "wait_mode": "NONE", "pit": "ORIG"},
        "S1_Orig_H15": {"terms": [], "thr": 125.0, "hold_d": 15, "wait_mode": "NONE", "pit": "ORIG"},
        "S1_Orig_H10": {"terms": [], "thr": 125.0, "hold_d": 10, "wait_mode": "NONE", "pit": "ORIG"},
        "S1_Orig_H05": {"terms": [], "thr": 125.0, "hold_d": 5, "wait_mode": "NONE", "pit": "ORIG"},
        "S1_Wait10_Q1Q2_H20": {"terms": [], "thr": 125.0, "hold_d": 20, "wait_mode": "Q1Q2_NOBRK", "wait_win": 10, "pit": "B_T1730_T1O"},
        "S1_Wait10_Q1Q2_H15": {"terms": [], "thr": 125.0, "hold_d": 15, "wait_mode": "Q1Q2_NOBRK", "wait_win": 10, "pit": "B_T1730_T1O"},
        "S1_Wait10_Q1Q2_H10": {"terms": [], "thr": 125.0, "hold_d": 10, "wait_mode": "Q1Q2_NOBRK", "wait_win": 10, "pit": "B_T1730_T1O"},
        "S1_Wait10_Q1Q2OrSp_H15": {"terms": [], "thr": 125.0, "hold_d": 15, "wait_mode": "Q1Q2_OR_SP15", "wait_win": 10, "pit": "B_T1730_T1O"},
        "S1_Wait05_Q1Q2_H15": {"terms": [], "thr": 125.0, "hold_d": 15, "wait_mode": "Q1Q2_NOBRK", "wait_win": 5, "pit": "B_T1730_T1O"},
        "S1_W4A_LayerA_H15": {"terms": layer_a_terms, "thr": 125.0, "hold_d": 15, "wait_mode": "NONE", "pit": "A_LE1500"},
        "S1_W4A_LayerB_H15": {"terms": layer_b_terms, "thr": 125.0, "hold_d": 15, "wait_mode": "NONE", "pit": "B_T1730_T1O"},
        "S1_W4A_LayerB_H20": {"terms": layer_b_terms, "thr": 125.0, "hold_d": 20, "wait_mode": "NONE", "pit": "B_T1730_T1O"},
        "S1_W4A_LayerB_H10": {"terms": layer_b_terms, "thr": 125.0, "hold_d": 10, "wait_mode": "NONE", "pit": "B_T1730_T1O"},
    }


def apply_readout(df: pd.DataFrame, spec: dict[str, Any] | None = None, w_mult: float = 1.0) -> np.ndarray:
    spec = spec or get_locked_spec()
    return harn.score_from_terms(df, BASE_COL, spec.get("terms", []), w_mult=w_mult)


def build_s1_queue_with_wait(
    df: pd.DataFrame,
    hub: dict[str, Any],
    slim_ctx: dict[str, Any] | None,
    sc_col: str,
    thr: float,
    end_cutoff: str | None = None,
    wait_mode: str = "NONE",
    wait_win: int = 10,
) -> dict[int, list[dict[str, Any]]]:
    """Build S1 queue; if wait_mode != NONE, wait up to wait_win days inside policy window for Table 2 ignition."""
    if wait_mode == "NONE" or slim_ctx is None:
        return w2be.build_fam_queue(df, "S1", hub, sc_col, thr, end_cutoff=end_cutoff)

    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    dates = hub["dates"]
    ac = hub["ac_ff"]
    m_keep = np.isfinite(df[sc_col].to_numpy(np.float64)) & (df[sc_col].to_numpy(np.float64) >= float(thr))
    if end_cutoff is not None:
        m_keep &= df["date"].astype(str).to_numpy() <= end_cutoff
    sub = df.loc[m_keep].sort_values(["date", sc_col, "pol_sc", "r1", "amt20_yi", "j"], ascending=[True, False, False, False, False, True], kind="mergesort")
    if sub.empty:
        return {}

    q: dict[int, list[dict[str, Any]]] = {}
    for ds, g in sub.groupby("date", sort=False):
        ts0 = d2i.get(str(ds), -1)
        if ts0 < 0 or ts0 >= T - 1:
            continue
        top5 = list(g.head(5).itertuples(index=False))
        # Check day-by-day k=0..wait_win; the first day ANY of top5 achieves causal Table 2 ignition AND buyable_next at tw+1
        found = False
        for k in range(0, int(wait_win) + 1):
            tw = ts0 + k
            if tw >= T - 1:
                break
            tw_s = str(dates[tw])
            if end_cutoff is not None and tw_s > end_cutoff:
                break
            cands_tw: list[dict[str, Any]] = []
            for rk, r in enumerate(top5, 1):
                tk = str(r.ticker)
                c6 = tk[:6]
                m = t2m.get(tk, -1)
                if m < 0:
                    continue
                st = query_daily_t2_state(slim_ctx, tw_s, c6)
                if st is None:
                    continue
                if wait_mode == "Q1Q2_NOBRK":
                    ok_res = (st["qc"] in (1.0, 2.0)) and (st["brk"] < 0.5)
                elif wait_mode == "Q1Q2_OR_SP15":
                    ok_res = ((st["qc"] in (1.0, 2.0)) or (st["spiral"] >= 1.5)) and (st["brk"] < 0.5)
                else:
                    ok_res = True
                if not ok_res:
                    continue
                ent_t = tw + 1
                ok_px = bool(hub["ht"][ent_t, m] and hub["buyable_v3"][ent_t, m] and np.isfinite(hub["ao"][ent_t, m]) and hub["ao"][ent_t, m] > 0)
                pac_v = float(hub["pac"][ent_t, m])
                ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(ac[tw, m])
                if ok_px and np.isfinite(ref_px) and ref_px > 0:
                    gap = float(hub["ao"][ent_t, m]) / ref_px - 1.0
                    rv = float(ac[tw, m] / ac[tw - 20, m] - 1.0) if (tw >= 20 and np.isfinite(ac[tw, m]) and np.isfinite(ac[tw - 20, m]) and ac[tw - 20, m] > 0) else 0.0
                    gap_ok = not (gap > 0.08 or (rv > 0.0 and gap > 0.05))
                else:
                    gap, gap_ok = 0.0, False
                cands_tw.append({
                    "m": int(m),
                    "score": float(getattr(r, sc_col)),
                    "rank": rk,
                    "buyable_next": bool(gap_ok),
                    "gap_pct": round(gap * 100.0, 2),
                    "name": str(r.name),
                    "sw2": str(r.sw2),
                })
            if any(c["buyable_next"] for c in cands_tw):
                q.setdefault(int(tw), []).extend(cands_tw)
                found = True
                break
        if not found:
            pass
    return q


def _hold_bps_per_day(trades: pd.DataFrame) -> float:
    if trades.empty:
        return 0.0
    hd = trades["hold_days"].clip(lower=1).sum()
    tot_r = (1.0 + trades["ret"]).prod() - 1.0
    return round(float(trades["ret"].sum() / max(hd, 1) * 10000.0), 1)


def eval_15_s1(df_iv: pd.DataFrame, hub: dict[str, Any], tags: dict[tuple[int, int], bool], slim_ctx: dict[str, Any] | None, spec: dict[str, Any]) -> dict[str, Any]:
    terms = spec.get("terms", [])
    thr0 = float(spec.get("thr", 125.0))
    hold_d = int(spec.get("hold_d", 40))
    hcfg = {"mode": "FIXED", "holds": {"S1": hold_d, "S2": 10, "S3": 10, "S4": 20}}
    wmode = spec.get("wait_mode", "NONE")
    wwin = int(spec.get("wait_win", 10))
    w_grid = (0.8, 1.0, 1.2) if terms else (1.0,)
    grid = []
    for wm in w_grid:
        tmp = df_iv[[c for c in ["date", "ticker", BASE_COL, "pol_sc", "r1", "amt20_yi", "j", "buyable_next", "gap_pct", "name", "sw2"] if c in df_iv.columns]].copy()
        tmp["sc_eval"] = apply_readout(df_iv, spec, w_mult=wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = float(thr0 + off)
            q = {"S1": build_s1_queue_with_wait(tmp, hub, slim_ctx, "sc_eval", th, end_cutoff="2025-06-30", wait_mode=wmode, wait_win=wwin)}
            sim = run_strict_sim(hub, None, q, tags, None, ("S1",), "2021-01-04", "2025-06-30", 30.0, "fusion", {"S1": th}, hcfg, {"mode": "FIXED"}, allow_same_day_swap=False)
            mi = w3e.slice_7metrics(sim, "2021-01-04", "2023-12-31")
            mv = w3e.slice_7metrics(sim, "2024-01-01", "2025-06-30", exclude_924=True)
            grid.append({"wm": wm, "thr": th, "is": mi["mult"], "val": mv["mult"], "comb": round(mi["mult"] * mv["mult"], 4)})
    return {
        "is_min15": min(g["is"] for g in grid),
        "val_min15": min(g["val"] for g in grid),
        "comb_min15": min(g["comb"] for g in grid),
    }


def get_locked_spec(variant: str = "wait") -> dict[str, Any]:
    """Locked S1 specification selected strictly on IS+VAL merit (zero VAULT knowledge).
    - 'wait' (primary): 1-10d policy window wait for Q1/Q2 or Spiral>=1.5 & NoBrk + 15d hold
      (SA min15=(1.54, 1.92), M3 IS+VAL=59.700x vs 30.589x baseline).
    - 'h15' (pure hold ablation): immediate T+1 entry + 15d hold (M3 IS+VAL=50.163x, bps/d=132.6).
    """
    if variant == "h15":
        return {"name": "S1_Orig_H15", "terms": [], "thr": 125.0, "hold_d": 15, "wait_mode": "NONE", "wait_win": 0, "pit": "ORIG_HOLD15"}
    return {"name": "S1_Wait10_Q1Q2OrSp_H15", "terms": [], "thr": 125.0, "hold_d": 15, "wait_mode": "Q1Q2_OR_SP15", "wait_win": 10, "pit": "B_T1730_T1O"}


def main() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    with open(cache_dir / "w4a_slim_t2_20250630.pkl", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(cache_dir / f"w4a_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    tags = eng.load_mapped_tags(hub, dfs)

    # Prebuild M3 baseline queues for S2, S3, S4 (locked Wave 2B / S3 Orig) in IS+VAL
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, 1.0)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "orig_sc", s4_t, 1.0)
    q_s2 = w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_2b", 91.0, end_cutoff="2025-06-30")
    q_s3 = w2be.build_fam_queue(dfs["S3"], "S3", hub, "score", 118.0, end_cutoff="2025-06-30")
    q_s4 = w2be.build_fam_queue(dfs["S4"], "S4", hub, "sc_2b", 118.0, end_cutoff="2025-06-30")

    cands = build_stage_candidates()
    results = {}
    print("=== S1 POLICY READOUT + HOLD ABLATION + WAIT-FOR-RESONANCE (IS+VAL STRICT LOCKED) ===")
    for cname, sp in cands.items():
        tmp = dfs["S1"].copy()
        tmp["sc_eval"] = apply_readout(tmp, sp, w_mult=1.0)
        q_s1 = build_s1_queue_with_wait(tmp, hub, slim_ctx, "sc_eval", float(sp["thr"]), "2025-06-30", sp["wait_mode"], int(sp.get("wait_win", 0)))
        hcfg = {"mode": "FIXED", "holds": {"S1": int(sp["hold_d"]), "S2": 10, "S3": 10, "S4": 20}}
        th_m = {"S1": float(sp["thr"]), "S2": 91.0, "S3": 118.0, "S4": 118.0}

        # Standalone S1
        sim_sa = run_strict_sim(hub, siphon, {"S1": q_s1}, tags, None, ("S1",), "2021-01-04", "2025-06-30", 30.0, "fusion", th_m, hcfg, {"mode": "FIXED"}, allow_same_day_swap=False)
        mi = w3e.slice_7metrics(sim_sa, "2021-01-04", "2023-12-31")
        mv = w3e.slice_7metrics(sim_sa, "2024-01-01", "2025-06-30", exclude_924=True)
        bps_d = _hold_bps_per_day(sim_sa["trades"])

        # Merged M3_clean (clean_no_yield)
        sim_m3 = run_strict_sim(hub, siphon, {"S1": q_s1, "S2": q_s2, "S3": q_s3, "S4": q_s4}, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2025-06-30", 30.0, "fusion", th_m, hcfg, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        m3_is = w3e.slice_7metrics(sim_m3, "2021-01-04", "2023-12-31")
        m3_vx = w3e.slice_7metrics(sim_m3, "2024-01-01", "2025-06-30", exclude_924=True)
        m3_iv = w3e.slice_7metrics(sim_m3, "2021-01-04", "2025-06-30", exclude_924=False)
        tr_s1 = sim_m3["trades"][sim_m3["trades"]["strat"] == "S1"]

        nb = eval_15_s1(dfs["S1"], hub, tags, slim_ctx, sp)
        results[cname] = {
            "sa_is": mi["mult"], "sa_is_n": mi["n"], "sa_vx": mv["mult"], "sa_vx_n": mv["n"], "sa_bps_d": bps_d,
            "m3_is": m3_is["mult"], "m3_vx": m3_vx["mult"], "m3_iv_all": m3_iv["mult"], "m3_s1_n": int(len(tr_s1)),
            "is_min15": nb["is_min15"], "val_min15": nb["val_min15"],
        }
        print(f"  {cname:24s} | SA: IS={mi['mult']:.3f}x({mi['n']}t) VAL={mv['mult']:.3f}x({mv['n']}t) bps/d={bps_d:5.1f} | min15=({nb['is_min15']:.2f},{nb['val_min15']:.2f}) | M3: IS={m3_is['mult']:.3f}x VALex={m3_vx['mult']:.3f}x IV={m3_iv['mult']:.3f}x (S1={len(tr_s1)}t)")

    with open(cache_dir / "r1_r9_s1_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"[S1 Done] Peak RSS={eng.rss_mb()} MB in {time.time()-t0:.1f}s")
    assert eng.rss_mb() < 1800.0


if __name__ == "__main__":
    main()
