#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_single_slot_fusions.py — Step 2 Single-Slot 100% Four-Architecture Fusion Experiments.
Tests Baseline, Arch A (Idle Fill), Arch B (Idle Fill + S1/S3 & V3 Preemption Yield),
Arch C (Priority Arbitration), and Arch D (S4 Synergy/Replacement) across:
  - Compliance versions: Original vs Pure Zero-Financial (E3 ZeroFin, E2 NoPreann, E2 PureZeroFin)
  - Entry timings: 14:55 EOD vs T+1 09:25 Open (+ Unified 4-Step Exit Tree)
  - V3.3 modes: Mode B (mechanical closed loop, primary) & Mode A (zero-stop check)
  - Windows: V3.3 Aligned (2021-01-04..2026-11-27) & Modern (2020-08-24..2026-12-01)
  - Friction: 30 bps, 50 bps, 120 bps
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR))
import _data_hub as dh  # noqa: E402
import _fusion_engine as fe  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _summarize(res: dict, base_res: dict | None = None, lo: str = "2021-01-04", hi: str = "2026-11-27") -> dict:
    w_specs = {
        "6Y": (lo, hi),
        "5Y": ("2022-01-01", hi),
        "IS": (lo, "2024-12-31"),
        "OOS": ("2025-01-01", hi),
        "VAULT": ("2025-07-01", hi),
        "Y2026": ("2026-01-01", hi),
    }
    out = {k: fe.compute_7metrics(res, w[0], w[1]) for k, w in w_specs.items()}
    if base_res is not None:
        tb = base_res["trades"]
        tf = res["trades"]
        tf_v3 = tf[tf["strat"].isin(["S1", "S2", "S3", "S4"])] if not tf.empty else tf
        bk = {(str(r.signal_date), str(r.ticker)): r for r in tb.itertuples(index=False)} if not tb.empty else {}
        fk = {(str(r.signal_date), str(r.ticker)): r for r in tf_v3.itertuples(index=False)} if not tf_v3.empty else {}
        disp = sorted(set(bk) - set(fk))
        gain = sorted(set(fk) - set(bk))
        out["collision"] = {
            "displaced_v3_n": len(disp),
            "displaced_v3_by_strat": pd.Series([bk[k].strat for k in disp]).value_counts().to_dict() if disp else {},
            "displaced_v3_mult": round(float(np.prod([1.0 + bk[k].ret for k in disp])), 3) if disp else 1.0,
            "gained_v3_n": len(gain),
            "gained_v3_mult": round(float(np.prod([1.0 + fk[k].ret for k in gain])), 3) if gain else 1.0,
            "n_swaps": len(res.get("preempt_swaps", [])),
        }
    return out


def main() -> None:
    t0 = time.time()
    hub = dh.build_or_load_px_hub("2026-12-02", use_cache=True)
    with open(dh.CACHE_DIR / "v33_signals.pkl", "rb") as f:
        v3_data = pickle.load(f)
    v3_sigs, v3_tags = v3_data["sigs"], v3_data["v3_tags"]
    e3_df = pd.read_parquet(dh.CACHE_DIR / "e3_scored_pool.parquet")
    e2_df = pd.read_parquet(dh.CACHE_DIR / "e2_scored_pool.parquet")

    qs = {
        "e3_orig_eod": fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_orig", 82.0, "tie_h1", "EOD"),
        "e3_zf_eod": fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_zf", 82.0, "tie_h1", "EOD"),
        "e3_orig_t1o": fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_orig", 82.0, "tie_h1", "OPEN"),
        "e3_zf_t1o": fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_zf", 82.0, "tie_h1", "OPEN"),

        "e2_orig_eod": fe.build_swing_queues(e2_df, hub, "E2", "sc_orig", 82.0, "amt_t_yi", "EOD"),
        "e2_nopre_eod": fe.build_swing_queues(e2_df, hub, "E2", "sc_nopreann", 82.0, "amt_t_yi", "EOD"),
        "e2_purezf_eod": fe.build_swing_queues(e2_df, hub, "E2", "sc_purezf", 82.0, "amt_t_yi", "EOD"),
        "e2_orig_t1o": fe.build_swing_queues(e2_df, hub, "E2", "sc_orig", 82.0, "amt_t_yi", "OPEN"),
        "e2_nopre_t1o": fe.build_swing_queues(e2_df, hub, "E2", "sc_nopreann", 82.0, "amt_t_yi", "OPEN"),
        "e2_purezf_t1o": fe.build_swing_queues(e2_df, hub, "E2", "sc_purezf", 82.0, "amt_t_yi", "OPEN"),
    }

    uni4_ovr = {"u_tp": 0.22, "u_sl": 0.08, "u_stall": 6, "u_maxh": 9, "u_trail_arm": 0.14, "u_trail_keep": 0.60}

    def _build_configs(ver_tag: str, e3_eod_k: str, e3_t1o_k: str, e2_eod_k: str, e2_t1o_k: str) -> list[tuple[str, dict]]:
        e3e, e3t = qs[e3_eod_k], qs[e3_t1o_k]
        e2e, e2t = qs[e2_eod_k], qs[e2_t1o_k]
        fams_all = ("S1", "S2", "S3", "S4")
        fams_no4 = ("S1", "S2", "S3")
        return [
            # Baseline
            ("BASE_V33", dict(v3_fams=fams_all, arch="BASELINE")),
            # Arch A: Idle Fill (No Preempt) — Pure causal EOD (eod_v3_guard="NONE") & 14:55 SCORE_T check & T+1 09:25 Open
            ("A1_E3_EOD_CAUSAL", dict(v3_fams=fams_all, e3_q=e3e, arch="ARCH_A", prio_order=("E3",), eod_v3_guard="NONE")),
            ("A2_E2_EOD_CAUSAL", dict(v3_fams=fams_all, e2_q=e2e, arch="ARCH_A", prio_order=("E2",), eod_v3_guard="NONE")),
            ("A3_BOTH_EOD_CAUSAL", dict(v3_fams=fams_all, e3_q=e3e, e2_q=e2e, arch="ARCH_A", prio_order=("E3", "E2"), eod_v3_guard="NONE")),
            ("A1s_E3_EOD_SCORET", dict(v3_fams=fams_all, e3_q=e3e, arch="ARCH_A", prio_order=("E3",), eod_v3_guard="SCORE_T")),
            ("A2s_E2_EOD_SCORET", dict(v3_fams=fams_all, e2_q=e2e, arch="ARCH_A", prio_order=("E2",), eod_v3_guard="SCORE_T")),
            ("A3s_BOTH_EOD_SCORET", dict(v3_fams=fams_all, e3_q=e3e, e2_q=e2e, arch="ARCH_A", prio_order=("E3", "E2"), eod_v3_guard="SCORE_T")),
            ("A4_E3_T1O", dict(v3_fams=fams_all, e3_q=e3t, arch="ARCH_A", prio_order=("E3",))),
            ("A5_E2_T1O", dict(v3_fams=fams_all, e2_q=e2t, arch="ARCH_A", prio_order=("E2",))),
            ("A6_BOTH_T1O", dict(v3_fams=fams_all, e3_q=e3t, e2_q=e2t, arch="ARCH_A", prio_order=("E3", "E2"))),
            ("A7_BOTH_T1O_UNI4", dict(v3_fams=fams_all, e3_q=e3t, e2_q=e2t, swing_exit_override=uni4_ovr, arch="ARCH_A", prio_order=("E3", "E2"))),
            ("A8_BOTH_EOD_SamedayOK", dict(v3_fams=fams_all, e3_q=e3e, e2_q=e2e, arch="ARCH_A", prio_order=("E3", "E2"), allow_same_day_0925_to_1455=True, eod_v3_guard="SCORE_T")),
            # Arch B: Idle Fill + Preemption Yield Switch
            ("B1_E3_EOD_YS1S3", dict(v3_fams=fams_all, e3_q=e3e, arch="ARCH_B", prio_order=("E3",), yield_swing_to=("S1", "S3"))),
            ("B2_E2_EOD_YS1S3", dict(v3_fams=fams_all, e2_q=e2e, arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3"))),
            ("B3_BOTH_EOD_YS1S3", dict(v3_fams=fams_all, e3_q=e3e, e2_q=e2e, arch="ARCH_B", prio_order=("E3", "E2"), yield_swing_to=("S1", "S3"))),
            ("B1b_E3_EOD_YV3", dict(v3_fams=fams_all, e3_q=e3e, arch="ARCH_B", prio_order=("E3",), yield_swing_to=("S1", "S3", "S2"))),
            ("B2b_E2_EOD_YV3", dict(v3_fams=fams_all, e2_q=e2e, arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
            ("B4_BOTH_EOD_YV3", dict(v3_fams=fams_all, e3_q=e3e, e2_q=e2e, arch="ARCH_B", prio_order=("E3", "E2"), yield_swing_to=("S1", "S3", "S2"))),
            ("B5_E3_T1O_YS1S3", dict(v3_fams=fams_all, e3_q=e3t, arch="ARCH_B", prio_order=("E3",), yield_swing_to=("S1", "S3"))),
            ("B6_BOTH_T1O_YS1S3", dict(v3_fams=fams_all, e3_q=e3t, e2_q=e2t, arch="ARCH_B", prio_order=("E3", "E2"), yield_swing_to=("S1", "S3"))),
            ("B7_BOTH_T1O_YV3", dict(v3_fams=fams_all, e3_q=e3t, e2_q=e2t, arch="ARCH_B", prio_order=("E3", "E2"), yield_swing_to=("S1", "S3", "S2"))),
            ("B8_E2_T1O_YV3", dict(v3_fams=fams_all, e2_q=e2t, arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
            ("B9_E3_T1O_YV3", dict(v3_fams=fams_all, e3_q=e3t, arch="ARCH_B", prio_order=("E3",), yield_swing_to=("S1", "S3", "S2"))),
            # Arch C: Priority Arbitration (T+1 09:25 Open)
            ("C1_S1S3E3E2S2S4", dict(v3_fams=fams_all, e3_q=e3t, e2_q=e2t, arch="ARCH_C", prio_order=("S1", "S3", "E3", "E2", "S2", "S4"))),
            ("C2_S1E3S3E2S2S4", dict(v3_fams=fams_all, e3_q=e3t, e2_q=e2t, arch="ARCH_C", prio_order=("S1", "E3", "S3", "E2", "S2", "S4"))),
            ("C3_S1S3S2E3E2S4", dict(v3_fams=fams_all, e3_q=e3t, e2_q=e2t, arch="ARCH_C", prio_order=("S1", "S3", "S2", "E3", "E2", "S4"))),
            ("C4_C1_PLUS_YS1S3", dict(v3_fams=fams_all, e3_q=e3t, e2_q=e2t, arch="ARCH_C", prio_order=("S1", "S3", "E3", "E2", "S2", "S4"), yield_swing_to=("S1", "S3"))),
            # Arch D: S4 Synergy / Replacement
            ("D0_NO_S4", dict(v3_fams=fams_no4, arch="BASELINE")),
            ("D1_NO_S4_PLUS_E3_EOD", dict(v3_fams=fams_no4, e3_q=e3e, arch="ARCH_B", prio_order=("E3",), yield_swing_to=("S1", "S3", "S2"))),
            ("D2_NO_S4_PLUS_E2_EOD", dict(v3_fams=fams_no4, e2_q=e2e, arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
            ("D3_NO_S4_PLUS_BOTH_EOD", dict(v3_fams=fams_no4, e3_q=e3e, e2_q=e2e, arch="ARCH_B", prio_order=("E3", "E2"), yield_swing_to=("S1", "S3", "S2"))),
            ("D4_NO_S4_PLUS_BOTH_T1O", dict(v3_fams=fams_no4, e3_q=e3t, e2_q=e2t, arch="ARCH_B", prio_order=("E3", "E2"), yield_swing_to=("S1", "S3", "S2"))),
            ("D4b_NO_S4_PLUS_E2_T1O", dict(v3_fams=fams_no4, e2_q=e2t, arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
            ("D5_S1S3S2_E3_S4_T1O", dict(v3_fams=fams_all, e3_q=e3t, arch="ARCH_C", prio_order=("S1", "S3", "S2", "E3", "S4"), yield_swing_to=("S1", "S3", "S2"))),
            ("D6_S1S3S2_E2_S4_T1O", dict(v3_fams=fams_all, e2_q=e2t, arch="ARCH_C", prio_order=("S1", "S3", "S2", "E2", "S4"), yield_swing_to=("S1", "S3", "S2"))),
        ]

    compliance_tracks = [
        ("ORIG", "e3_orig_eod", "e3_orig_t1o", "e2_orig_eod", "e2_orig_t1o"),
        ("ZEROFIN", "e3_zf_eod", "e3_zf_t1o", "e2_nopre_eod", "e2_nopre_t1o"),
        ("PURE_ZF", "e3_zf_eod", "e3_zf_t1o", "e2_purezf_eod", "e2_purezf_t1o"),
    ]

    all_results: dict = {"mode_b_aligned": {}, "mode_b_modern2020": {}, "mode_a_aligned": {}, "friction_check": {}}

    # 1. Mode B Aligned (2021-01-04 .. 2026-11-27) across ORIG, ZEROFIN, PURE_ZF at 30 bps
    res_base_b = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PURE_TIME_NO_SL", rt_bps=30, arch="BASELINE")
    for trk, k3e, k3t, k2e, k2t in compliance_tracks:
        print(f"\n================ MODE B ALIGNED (2021-01-04..2026-11-27 @ 30bps) [{trk}] ================")
        all_results["mode_b_aligned"][trk] = {}
        for cname, kw in _build_configs(trk, k3e, k3t, k2e, k2t):
            res = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PURE_TIME_NO_SL", rt_bps=30, **kw)
            ev = _summarize(res, base_res=res_base_b, lo="2021-01-04", hi="2026-11-27")
            all_results["mode_b_aligned"][trk][cname] = ev
            d6, dis, doos, dv = ev["6Y"], ev["IS"], ev["OOS"], ev["VAULT"]
            col = ev.get("collision", {})
            print(
                f"  {cname:22s} | 6Y={d6['mult']:6.2f}x(n={d6['n']:3d},wr={d6['wr_pct']:4.1f}%,mdd={d6['mdd_pct']:6.2f}%,ex3={d6['ex3_mult']:5.2f}x,bps={d6['bps_per_day']:4.1f},x300={d6['excess_csi300_pp']:+7.1f}%) "
                f"| IS={dis['mult']:5.2f}x OOS={doos['mult']:5.2f}x VLT={dv['mult']:4.2f}x "
                f"| disp={col.get('displaced_v3_n',0):2d}({col.get('displaced_v3_mult',1):.2f}x) swp={col.get('n_swaps',0):2d} {d6['by_strat']}"
            )

    # 2. Modern 2020-08-24 .. 2026-12-01 (Mode B, ZEROFIN & PURE_ZF vs ORIG)
    res_base_mod = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2020-08-24", "2026-12-01", "PURE_TIME_NO_SL", rt_bps=30, arch="BASELINE")
    for trk, k3e, k3t, k2e, k2t in compliance_tracks:
        print(f"\n================ MODE B FULL MODERN (2020-08-24..2026-12-01 @ 30bps) [{trk}] ================")
        all_results["mode_b_modern2020"][trk] = {}
        for cname, kw in _build_configs(trk, k3e, k3t, k2e, k2t):
            if cname not in ("BASE_V33", "A1_E3_EOD_CAUSAL", "A2_E2_EOD_CAUSAL", "A2s_E2_EOD_SCORET", "A4_E3_T1O", "A5_E2_T1O", "A6_BOTH_T1O", "B1_E3_EOD_YS1S3", "B2_E2_EOD_YS1S3", "B3_BOTH_EOD_YS1S3", "B2b_E2_EOD_YV3", "B7_BOTH_T1O_YV3", "B8_E2_T1O_YV3", "B9_E3_T1O_YV3", "C1_S1S3E3E2S2S4", "D0_NO_S4", "D4b_NO_S4_PLUS_E2_T1O", "D6_S1S3S2_E2_S4_T1O"):
                continue
            res = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2020-08-24", "2026-12-01", "PURE_TIME_NO_SL", rt_bps=30, **kw)
            ev = _summarize(res, base_res=res_base_mod, lo="2020-08-24", hi="2026-12-01")
            all_results["mode_b_modern2020"][trk][cname] = ev
            d6, dis, doos, dv = ev["6Y"], ev["IS"], ev["OOS"], ev["VAULT"]
            print(f"  {cname:22s} | MOD={d6['mult']:6.2f}x(n={d6['n']:3d},wr={d6['wr_pct']:4.1f}%,mdd={d6['mdd_pct']:6.2f}%,ex3={d6['ex3_mult']:5.2f}x) | IS={dis['mult']:5.2f}x OOS={doos['mult']:5.2f}x VLT={dv['mult']:4.2f}x")

    # 3. Mode A Compatibility Check (Aligned 2021-01-04..2026-11-27, PURE_ZF)
    res_base_a = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PEAK_IN_WINDOW", rt_bps=30, arch="BASELINE")
    print("\n================ MODE A COMPATIBILITY CHECK (2021-01-04..2026-11-27 @ 30bps) [PURE_ZF] ================")
    for cname, kw in _build_configs("PURE_ZF", "e3_zf_eod", "e3_zf_t1o", "e2_purezf_eod", "e2_purezf_t1o"):
        if cname not in ("BASE_V33", "A1_E3_EOD_CAUSAL", "A2_E2_EOD_CAUSAL", "A4_E3_T1O", "A6_BOTH_T1O", "B1_E3_EOD_YS1S3", "B3_BOTH_EOD_YS1S3", "B4_BOTH_EOD_YV3", "B7_BOTH_T1O_YV3", "B8_E2_T1O_YV3", "B9_E3_T1O_YV3", "C1_S1S3E3E2S2S4", "D4b_NO_S4_PLUS_E2_T1O", "D6_S1S3S2_E2_S4_T1O"):
            continue
        res = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PEAK_IN_WINDOW", rt_bps=30, **kw)
        ev = _summarize(res, base_res=res_base_a, lo="2021-01-04", hi="2026-11-27")
        all_results["mode_a_aligned"][cname] = ev
        d6, dis, doos = ev["6Y"], ev["IS"], ev["OOS"]
        col = ev.get("collision", {})
        print(f"  {cname:22s} | ModeA_6Y={d6['mult']:13.1f}x(n={d6['n']:3d},mdd={d6['mdd_pct']:5.1f}%) | OOS={doos['mult']:7.2f}x | disp={col.get('displaced_v3_n',0):2d} swp={col.get('n_swaps',0):2d}")

    # 4. Friction 30/50/120 bps check on top/representative specs (Mode B Aligned, ORIG, ZEROFIN, PURE_ZF)
    print("\n================ FRICTION STRESS TEST (30 / 50 / 120 bps, Mode B Aligned) ================")
    for trk, k3e, k3t, k2e, k2t in compliance_tracks:
        all_results["friction_check"][trk] = {}
        cfgs = dict(_build_configs(trk, k3e, k3t, k2e, k2t))
        for cname in ("BASE_V33", "A2_E2_EOD_CAUSAL", "A2s_E2_EOD_SCORET", "A4_E3_T1O", "B2b_E2_EOD_YV3", "B3_BOTH_EOD_YS1S3", "B7_BOTH_T1O_YV3", "B8_E2_T1O_YV3", "B9_E3_T1O_YV3", "C1_S1S3E3E2S2S4", "D4b_NO_S4_PLUS_E2_T1O", "D6_S1S3S2_E2_S4_T1O"):
            all_results["friction_check"][trk][cname] = {}
            parts = []
            for bps in (30, 50, 120):
                r = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PURE_TIME_NO_SL", rt_bps=bps, **cfgs[cname])
                ev = _summarize(r, lo="2021-01-04", hi="2026-11-27")
                all_results["friction_check"][trk][cname][f"{bps}bps"] = ev
                parts.append(f"@{bps}={ev['6Y']['mult']:.2f}x(OOS={ev['OOS']['mult']:.2f}x)")
            print(f"  [{trk:7s}] {cname:22s} | " + " | ".join(parts))

    (dh.WORK_DIR / "step2_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[Step 2 Complete in {time.time()-t0:.1f}s] Saved step2_results.json | Peak RSS={dh.rss_mb()} MB")


if __name__ == "__main__":
    main()
