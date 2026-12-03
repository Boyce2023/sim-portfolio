#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_standalone_and_overlap.py — Step 1 Standalone Ecology 7-Metric Tables & V3.3 Idle/Collision Anatomy.
Covers S1, S2, S3, S4, V3.3 Merged (Mode B & Mode A), E3 (Orig/ZeroFin x 14:55/T+1 09:25),
and E2 (Orig/NoPreann/PureZF x 14:55/T+1 09:25), plus exact V3.3 cash-day overlap & displaced-trade P&L.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR))
import _data_hub as dh  # noqa: E402
import _fusion_engine as fe  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _eval_suite(res: dict, is_modern_2020: bool = False) -> dict:
    # Standardized windows (both V3.3 aligned 2021-01-04..2026-11-27 AND Full Modern 2020-08-24..2026-12-01)
    lo_all = "2020-08-24" if is_modern_2020 else "2021-01-04"
    hi_end = str(res["dates"][-1])
    wins = {
        "FULL_ALN": (lo_all, hi_end),
        "V33_6Y": ("2021-01-04", "2026-11-27"),
        "IS": (lo_all, "2024-12-31"),
        "OOS": ("2025-01-01", hi_end),
        "VAULT": ("2025-07-01", hi_end),
        "Y2026": ("2026-01-01", hi_end),
    }
    return {k: fe.compute_7metrics(res, w[0], w[1]) for k, w in wins.items()}


def _analyze_overlap_and_displacement(
    hub: dict,
    res_base: dict,
    res_fused: dict,
    cand_q: dict[int, list[dict]],
    v3_sigs: dict,
    v3_tags: dict,
    start_date: str,
    end_date: str,
) -> dict:
    """Measure signal landing vs V3.3 cash/held days AND exact V3.3 trades displaced by swing holds."""
    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1

    # Owner per day in pure V3.3 baseline (index by global hub t)
    v3_owner = {i0 + k: str(ow) for k, ow in enumerate(res_base["owner"])}
    v3_held = {i0 + k: bool(hf > 0.5) for k, hf in enumerate(res_base["held_frac"])}

    n_days_tot = i1 - i0 + 1
    n_cash_days = sum(1 for t in range(i0, i1 + 1) if not v3_held[t])
    by_strat_days = pd.Series([v3_owner[t] for t in range(i0, i1 + 1)]).value_counts().to_dict()

    sig_days_in_win = sorted(t for t in cand_q.keys() if i0 <= t <= i1)
    on_cash = 0
    on_held_by = {"S1": 0, "S2": 0, "S3": 0, "S4": 0}
    on_v3_exit_day = 0
    for t in sig_days_in_win:
        if not v3_held[t]:
            on_cash += 1
        else:
            ow = v3_owner[t]
            on_held_by[ow] = on_held_by.get(ow, 0) + 1

    # Displaced V3.3 trades comparison (baseline V3.3 trades vs V3.3 trades inside fused Arch A)
    tb = res_base["trades"]
    tf = res_fused["trades"]
    tf_v3 = tf[tf["strat"].isin(["S1", "S2", "S3", "S4"])] if not tf.empty else tf

    b_keys = {(str(r.signal_date), str(r.ticker)): r for r in tb.itertuples(index=False)} if not tb.empty else {}
    f_keys = {(str(r.signal_date), str(r.ticker)): r for r in tf_v3.itertuples(index=False)} if not tf_v3.empty else {}
    displaced_keys = sorted(set(b_keys) - set(f_keys))
    gained_keys = sorted(set(f_keys) - set(b_keys))

    disp_rows = [
        {
            "strat": b_keys[k].strat, "signal_date": b_keys[k].signal_date, "entry_date": b_keys[k].entry_date,
            "exit_date": b_keys[k].exit_date, "ticker": b_keys[k].ticker, "name": b_keys[k].name,
            "ret_pct": b_keys[k].ret_pct,
        }
        for k in displaced_keys
    ]
    disp_mult = float(np.prod([1.0 + b_keys[k].ret for k in displaced_keys])) if displaced_keys else 1.0
    disp_by_s = pd.Series([b_keys[k].strat for k in displaced_keys]).value_counts().to_dict() if displaced_keys else {}
    gain_mult = float(np.prod([1.0 + f_keys[k].ret for k in gained_keys])) if gained_keys else 1.0

    # Swing trades taken in Arch A
    tf_sw = tf[tf["strat"].isin(["E3", "E2"])] if not tf.empty else tf
    sw_mult = float(np.prod(1.0 + tf_sw["ret"].to_numpy())) if not tf_sw.empty else 1.0

    return {
        "n_days_total": n_days_tot,
        "v3_cash_days": n_cash_days,
        "v3_cash_pct": round(n_cash_days / max(n_days_tot, 1) * 100.0, 1),
        "v3_held_days_by_strat": by_strat_days,
        "swing_signal_days": len(sig_days_in_win),
        "swing_on_v3_cash_days": on_cash,
        "swing_on_v3_cash_pct": round(on_cash / max(len(sig_days_in_win), 1) * 100.0, 1),
        "swing_on_v3_held_days": on_held_by,
        "archA_swing_trades_taken": int(len(tf_sw)),
        "archA_swing_trades_mult": round(sw_mult, 3),
        "displaced_v3_trades_n": len(displaced_keys),
        "displaced_v3_by_strat": disp_by_s,
        "displaced_v3_trades_mult": round(disp_mult, 3),
        "displaced_v3_mean_ret_pct": round(float(np.mean([b_keys[k].ret for k in displaced_keys]) * 100.0), 2) if displaced_keys else 0.0,
        "gained_v3_shift_n": len(gained_keys),
        "gained_v3_shift_mult": round(gain_mult, 3),
        "displaced_details": disp_rows,
    }


def main() -> None:
    hub = dh.build_or_load_px_hub("2026-12-02", use_cache=True)
    with open(dh.CACHE_DIR / "v33_signals.pkl", "rb") as f:
        v3_data = pickle.load(f)
    v3_sigs, v3_tags = v3_data["sigs"], v3_data["v3_tags"]
    e3_df = pd.read_parquet(dh.CACHE_DIR / "e3_scored_pool.parquet")
    e2_df = pd.read_parquet(dh.CACHE_DIR / "e2_scored_pool.parquet")

    # 1. Standalone Ecology Table (30 bps primary + 50 bps)
    print("\n================ STEP 1A: STANDALONE 7-METRIC ECOLOGY (30 bps, 2021-01-04..2026-11-27 & 2020-08-24..2026-12-01) ================")
    standalone_res: dict[str, dict] = {}

    for lbl, fams, mode_k in [
        ("S1_Policy_V33_ModeB", ("S1",), "PURE_TIME_NO_SL"),
        ("S2_Rot_V3_ModeB", ("S2",), "PURE_TIME_NO_SL"),
        ("S3_Main_V3_ModeB", ("S3",), "PURE_TIME_NO_SL"),
        ("S4_USMap_V3_ModeB", ("S4",), "PURE_TIME_NO_SL"),
        ("V33_Merged_ModeB", ("S1", "S2", "S3", "S4"), "PURE_TIME_NO_SL"),
        ("V33_Merged_ModeA", ("S1", "S2", "S3", "S4"), "PEAK_IN_WINDOW"),
    ]:
        res = fe.run_single_slot_sim(
            hub, v3_sigs, v3_tags, start_date="2021-01-04", end_date="2026-11-27",
            v3_mode=mode_k, v3_fams=fams, rt_bps=30, arch="BASELINE",
        )
        ev = _eval_suite(res, is_modern_2020=False)
        standalone_res[lbl] = ev
        d = ev["V33_6Y"]
        dis, doos, dv = ev["IS"], ev["OOS"], ev["VAULT"]
        print(
            f"  {lbl:22s} | 6Y: n={d['n']:3d} wr={d['wr_pct']:4.1f}% mean={d['mean_pct']:+5.2f}% med={d['med_pct']:+5.2f}% "
            f"mult={d['mult']:8.3f}x ex3={d['ex3_mult']:6.3f}x mdd={d['mdd_pct']:6.2f}% bps/d={d['bps_per_day']:5.1f} hd={d['avg_hold_days']:4.1f}d x300={d['excess_csi300_pp']:+7.1f}% "
            f"| IS={dis['mult']:.2f}x OOS={doos['mult']:.2f}x VLT={dv['mult']:.2f}x"
        )

    # Swing Engines across 30 bps (and 50 bps) over BOTH 2020-08-24..2026-12-01 and 2021-01-04..2026-11-27
    q_map = {
        "E3_ORIG_EOD": ("E3", fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_orig", 82.0, "tie_h1", "EOD")),
        "E3_ZEROFIN_EOD": ("E3", fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_zf", 82.0, "tie_h1", "EOD")),
        "E3_ORIG_T1O": ("E3", fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_orig", 82.0, "tie_h1", "OPEN")),
        "E3_ZEROFIN_T1O": ("E3", fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_zf", 82.0, "tie_h1", "OPEN")),
        "E2_ORIG_EOD": ("E2", fe.build_swing_queues(e2_df, hub, "E2", "sc_orig", 82.0, "amt_t_yi", "EOD")),
        "E2_NOPREANN_EOD": ("E2", fe.build_swing_queues(e2_df, hub, "E2", "sc_nopreann", 82.0, "amt_t_yi", "EOD")),
        "E2_PUREZF_EOD": ("E2", fe.build_swing_queues(e2_df, hub, "E2", "sc_purezf", 82.0, "amt_t_yi", "EOD")),
        "E2_ORIG_T1O": ("E2", fe.build_swing_queues(e2_df, hub, "E2", "sc_orig", 82.0, "amt_t_yi", "OPEN")),
        "E2_NOPREANN_T1O": ("E2", fe.build_swing_queues(e2_df, hub, "E2", "sc_nopreann", 82.0, "amt_t_yi", "OPEN")),
        "E2_PUREZF_T1O": ("E2", fe.build_swing_queues(e2_df, hub, "E2", "sc_purezf", 82.0, "amt_t_yi", "OPEN")),
    }
    print("--- Swing Engines (Full Modern 2020-08-24..2026-12-01 & Aligned 2021-01-04..2026-11-27 @ 30bps) ---")
    for lbl, (fam, q) in q_map.items():
        kw = {"e3_q": q} if fam == "E3" else {"e2_q": q}
        res_m = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, start_date="2020-08-24", end_date="2026-12-01", rt_bps=30, arch="SWING_ONLY", prio_order=(fam,), **kw)
        ev_m = _eval_suite(res_m, is_modern_2020=True)
        standalone_res[lbl] = ev_m
        d = ev_m["FULL_ALN"]; da = ev_m["V33_6Y"]
        print(
            f"  {lbl:22s} | MOD: n={d['n']:3d} wr={d['wr_pct']:4.1f}% mean={d['mean_pct']:+5.2f}% med={d['med_pct']:+5.2f}% "
            f"mult={d['mult']:6.2f}x ex3={d['ex3_mult']:5.2f}x mdd={d['mdd_pct']:6.2f}% bps/d={d['bps_per_day']:4.1f} hd={d['avg_hold_days']:4.1f}d x300={d['excess_csi300_pp']:+7.1f}% "
            f"| 6Y={da['mult']:6.2f}x(n={da['n']:2d})"
        )

    # 2. V3.3 Cash-Day Complementarity & Arch A Displaced V3.3 Trade Audit
    print("\n================ STEP 1B: V3.3 IDLE-DAY OVERLAP & COLLISION AUDIT (2021-01-04..2026-11-27) ================")
    overlap_res = {}
    for m_key, m_str in [("Mode_B", "PURE_TIME_NO_SL"), ("Mode_A", "PEAK_IN_WINDOW")]:
        res_b = fe.run_single_slot_sim(
            hub, v3_sigs, v3_tags, start_date="2021-01-04", end_date="2026-11-27",
            v3_mode=m_str, rt_bps=30, arch="BASELINE",
        )
        overlap_res[m_key] = {}
        for sw_lbl in ("E3_ORIG_EOD", "E3_ZEROFIN_EOD", "E3_ZEROFIN_T1O", "E2_ORIG_EOD", "E2_NOPREANN_EOD", "E2_PUREZF_EOD", "E2_ORIG_T1O"):
            fam, q = q_map[sw_lbl]
            kw = {"e3_q": q} if fam == "E3" else {"e2_q": q}
            res_f = fe.run_single_slot_sim(
                hub, v3_sigs, v3_tags, start_date="2021-01-04", end_date="2026-11-27",
                v3_mode=m_str, rt_bps=30, arch="ARCH_A", prio_order=(fam,), **kw,
            )
            ov = _analyze_overlap_and_displacement(hub, res_b, res_f, q, v3_sigs, v3_tags, "2021-01-04", "2026-11-27")
            overlap_res[m_key][sw_lbl] = ov
            print(
                f"  [{m_key}] {sw_lbl:16s} | V3_Cash={ov['v3_cash_days']}/{ov['n_days_total']}({ov['v3_cash_pct']}%) "
                f"| SigDays={ov['swing_signal_days']:3d} onCash={ov['swing_on_v3_cash_days']:3d}({ov['swing_on_v3_cash_pct']:4.1f}%) "
                f"onHeld={ov['swing_on_v3_held_days']} | ArchA_Sw={ov['archA_swing_trades_taken']:2d}({ov['archA_swing_trades_mult']:5.2f}x) "
                f"| Displaced_V3={ov['displaced_v3_trades_n']:2d}({ov['displaced_v3_by_strat']}, mult={ov['displaced_v3_trades_mult']:.3f}x, mean={ov['displaced_v3_mean_ret_pct']:+.2f}%)"
            )

    (dh.WORK_DIR / "step1_results.json").write_text(
        json.dumps({"standalone": standalone_res, "overlap": overlap_res}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\n[Step 1 Complete] Saved step1_results.json | Peak RSS={dh.rss_mb()} MB")


if __name__ == "__main__":
    main()
