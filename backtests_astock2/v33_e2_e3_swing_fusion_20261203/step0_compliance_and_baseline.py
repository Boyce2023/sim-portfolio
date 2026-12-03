#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_compliance_and_baseline.py — Step 0 Verification & Zero-Financial Compliance Ablation:
  1) Exact 100% Parity Check for V3.3 (Mode B: IS 5.342x / OOS 6.479x / 5Y 47.116x / 6Y 34.612x & Mode A: 167 trades)
  2) Exact 100% Parity Check for E3 (SC_H_ELITE_R2, 48 trades) & E2 (E2_Human_R2, 85 trades)
  3) Zero-Financial / Zero-Valuation / Zero-Preannounce Compliance Audit & Ablations:
     - E3: Original vs Pure Zero-Fin (d4_pb_mrq removed)
     - E2: Original vs Zero-Preann (d7_earn_pre_neg_90d removed) vs Pure Zero-Fin (also d7_fund_pct_float removed)
  4) 14:55 EOD vs T+1 09:25 Open execution comparison (native exit tree & unified 4-step exit tree)
Zero yfinance (D12). Read-only on upstream files.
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


def main() -> None:
    hub = dh.build_or_load_px_hub("2026-12-02", use_cache=True)
    with open(dh.CACHE_DIR / "v33_signals.pkl", "rb") as f:
        v3_data = pickle.load(f)
    v3_sigs, v3_tags = v3_data["sigs"], v3_data["v3_tags"]

    e3_df = pd.read_parquet(dh.CACHE_DIR / "e3_scored_pool.parquet")
    e2_df = pd.read_parquet(dh.CACHE_DIR / "e2_scored_pool.parquet")
    j5 = json.loads(dh.V33_RES_JSON.read_text())

    # ------------------------------------------------------------------
    # 1. Exact V3.3 Baseline Parity Verification (2021-01-04 .. 2026-11-27)
    # ------------------------------------------------------------------
    print("\n================ 1. V3.3 长线策略 PARITY AUDIT ================")
    v3_parity = {}
    for m_key, m_str in [("Mode_B", "PURE_TIME_NO_SL"), ("Mode_A", "PEAK_IN_WINDOW")]:
        res = fe.run_single_slot_sim(
            hub, v3_sigs, v3_tags, start_date="2021-01-04", end_date="2026-11-27",
            v3_mode=m_str, rt_bps=30, arch="BASELINE",
        )
        tr = res["trades"]
        ref_tr = pd.DataFrame(j5["merged"]["V33_Base_SW2"][m_key]["trades"])
        ref_w = j5["merged"]["V33_Base_SW2"][m_key]["windows"]

        n_match = len(tr) == len(ref_tr)
        same_tk = bool((tr["ticker"].values == ref_tr["ticker"].values).all()) if n_match else False
        same_sd = bool((tr["signal_date"].values == ref_tr["signal_date"].values).all()) if n_match else False
        max_rd = float(np.max(np.abs(tr["ret"].to_numpy() - ref_tr["ret"].to_numpy()))) if n_match else 999.0

        m_is = fe.compute_7metrics(res, "2021-01-04", "2024-12-31")
        m_oos = fe.compute_7metrics(res, "2025-01-01", "2026-11-27")
        m_5y = fe.compute_7metrics(res, "2022-01-01", "2026-11-27")
        m_6y = fe.compute_7metrics(res, "2021-01-04", "2026-11-27")
        print(
            f"  [V3.3 {m_key}] n={len(tr)} (ref={len(ref_tr)}) same_tk={same_tk} same_sd={same_sd} max_ret_diff={max_rd:.2e}\n"
            f"    Sim: IS={m_is['mult']:.3f}x OOS={m_oos['mult']:.3f}x 5Y={m_5y['mult']:.3f}x 6Y={m_6y['mult']:.3f}x\n"
            f"    Ref: IS={ref_w['IS']['mult']:.3f}x OOS={ref_w['OOS']['mult']:.3f}x 5Y={ref_w['5Y']['mult']:.3f}x 6Y={ref_w['6Y']['mult']:.3f}x"
        )
        v3_parity[m_key] = {
            "n_sim": int(len(tr)), "n_ref": int(len(ref_tr)), "exact_match": bool(same_tk and same_sd and max_rd < 1e-6),
            "max_ret_diff": max_rd, "IS": m_is, "OOS": m_oos, "5Y": m_5y, "6Y": m_6y,
        }

    # Check V3.3 Extended to 2026-12-01 & 2026-12-02 (Mode B)
    res_ext = fe.run_single_slot_sim(
        hub, v3_sigs, v3_tags, start_date="2021-01-04", end_date="2026-12-02",
        v3_mode="PURE_TIME_NO_SL", rt_bps=30, arch="BASELINE",
    )
    print(f"  [V3.3 Mode_B Extended 2021-01-04..2026-12-02] n={len(res_ext['trades'])}, last trade: {res_ext['trades'].tail(1)[['strat','signal_date','entry_date','exit_date','ticker','name','ret_pct']].to_dict('records')}")

    # ------------------------------------------------------------------
    # 2. E3 & E2 Original Parity vs Upstream trades_best.csv
    # ------------------------------------------------------------------
    print("\n================ 2. E3 & E2 STANDALONE PARITY ================")
    e3_ref = pd.read_csv(dh.E3_DIR_R2 / "trades_best.csv")
    e2_ref = pd.read_csv(dh.E2_DIR_R2 / "trades_best.csv")

    q_e3_orig_eod = fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_orig", 82.0, "tie_h1", buy_mode="EOD")
    res_e3_50 = fe.run_single_slot_sim(
        hub, v3_sigs, v3_tags, start_date="2020-08-24", end_date="2026-12-01",
        rt_bps=50, e3_q=q_e3_orig_eod, arch="SWING_ONLY", prio_order=("E3",),
    )
    tr3 = res_e3_50["trades"]
    m3_full = fe.compute_7metrics(res_e3_50, "2020-08-24", "2026-12-01")
    e3_same = (len(tr3) == len(e3_ref)) and bool((tr3["code"].astype(str).values == e3_ref["code"].astype(str).str.zfill(6).values).all()) and bool((tr3["entry_date"].values == e3_ref["buy_date"].values).all())
    print(f"  [E3 Orig EOD @50bps] n={len(tr3)} (ref={len(e3_ref)}) exact_codes_dates={e3_same} mult={m3_full['mult']:.2f}x wr={m3_full['wr_pct']}% mdd={m3_full['mdd_pct']}%")

    q_e2_orig_eod = fe.build_swing_queues(e2_df, hub, "E2", "sc_orig", 82.0, "amt_t_yi", buy_mode="EOD")
    res_e2_30 = fe.run_single_slot_sim(
        hub, v3_sigs, v3_tags, start_date="2020-08-24", end_date="2026-12-01",
        rt_bps=30, e2_q=q_e2_orig_eod, arch="SWING_ONLY", prio_order=("E2",),
    )
    tr2 = res_e2_30["trades"]
    m2_full = fe.compute_7metrics(res_e2_30, "2020-08-24", "2026-12-01")
    e2_same = (len(tr2) == len(e2_ref)) and bool((tr2["code"].astype(str).values == e2_ref["code"].astype(str).str.zfill(6).values).all()) and bool((tr2["entry_date"].values == e2_ref["entry_date"].values).all())
    print(f"  [E2 Orig EOD @30bps] n={len(tr2)} (ref={len(e2_ref)}) exact_codes_dates={e2_same} mult={m2_full['mult']:.2f}x wr={m2_full['wr_pct']}% mdd={m2_full['mdd_pct']}%")
    if not e2_same:
        # Print first mismatch if any
        for k in range(min(len(tr2), len(e2_ref))):
            if str(tr2.iloc[k]["code"]) != str(e2_ref.iloc[k]["code"]).zfill(6) or tr2.iloc[k]["entry_date"] != e2_ref.iloc[k]["entry_date"]:
                print("    First E2 diff at", k, tr2.iloc[k][["entry_date","exit_date","code","ret_pct","exit_reason"]].to_dict(), "vs", e2_ref.iloc[k][["entry_date","exit_date","code","net30_ret_pct","exit_rsn"]].to_dict())
                break

    # ------------------------------------------------------------------
    # 3. Zero-Financial Compliance Ablations + Timing (14:55 EOD vs T+1 09:25 Open)
    # ------------------------------------------------------------------
    print("\n================ 3. COMPLIANCE ABLATION & 14:55 vs T+1 09:25 ================")
    specs = [
        ("E3_ORIG_EOD", "E3", e3_df, "he_r2_score_orig", 82.0, "tie_h1", "EOD", None, None, 50),
        ("E3_ZEROFIN_EOD", "E3", e3_df, "he_r2_score_zf", 82.0, "tie_h1", "EOD", None, None, 50),
        ("E3_ORIG_T1O_ALL", "E3", e3_df, "he_r2_score_orig", 82.0, "tie_h1", "OPEN", None, None, 50),
        ("E3_ORIG_T1O_GAP5", "E3", e3_df, "he_r2_score_orig", 82.0, "tie_h1", "OPEN", 0.05, None, 50),
        ("E3_ZEROFIN_T1O_ALL", "E3", e3_df, "he_r2_score_zf", 82.0, "tie_h1", "OPEN", None, None, 50),
        ("E3_ZEROFIN_T1O_GAP5", "E3", e3_df, "he_r2_score_zf", 82.0, "tie_h1", "OPEN", 0.05, None, 50),
        ("E3_ZEROFIN_T1O_UNI4", "E3", e3_df, "he_r2_score_zf", 82.0, "tie_h1", "OPEN", None, {"u_tp": 0.30, "u_sl": 0.08, "u_stall": 5, "u_maxh": 8, "u_trail_arm": 0.16, "u_trail_keep": 0.60}, 50),

        ("E2_ORIG_EOD", "E2", e2_df, "sc_orig", 82.0, "amt_t_yi", "EOD", None, None, 30),
        ("E2_NOPREANN_EOD", "E2", e2_df, "sc_nopreann", 82.0, "amt_t_yi", "EOD", None, None, 30),
        ("E2_PUREZF_EOD", "E2", e2_df, "sc_purezf", 82.0, "amt_t_yi", "EOD", None, None, 30),
        ("E2_ORIG_T1O_ALL", "E2", e2_df, "sc_orig", 82.0, "amt_t_yi", "OPEN", None, None, 30),
        ("E2_ORIG_T1O_GAP5", "E2", e2_df, "sc_orig", 82.0, "amt_t_yi", "OPEN", 0.05, None, 30),
        ("E2_NOPREANN_T1O_ALL", "E2", e2_df, "sc_nopreann", 82.0, "amt_t_yi", "OPEN", None, None, 30),
        ("E2_PUREZF_T1O_ALL", "E2", e2_df, "sc_purezf", 82.0, "amt_t_yi", "OPEN", None, None, 30),
        ("E2_PUREZF_T1O_UNI4", "E2", e2_df, "sc_purezf", 82.0, "amt_t_yi", "OPEN", None, {"u_tp": 0.16, "u_sl": 0.08, "u_stall": 7, "u_maxh": 10, "u_trail_arm": 0.12, "u_trail_keep": 0.60}, 30),
    ]

    ablation_rows = {}
    for lbl, fam, df_src, sc_c, thr, tie_c, bm, mgap, u_ovr, def_bps in specs:
        q = fe.build_swing_queues(df_src, hub, fam, sc_c, thr, tie_c, buy_mode=bm, max_gap_t1o=mgap)
        kw = {"e3_q": q} if fam == "E3" else {"e2_q": q}
        row_bps = {}
        for bps in (30, 50, 120):
            res = fe.run_single_slot_sim(
                hub, v3_sigs, v3_tags, start_date="2020-08-24", end_date="2026-12-01",
                rt_bps=bps, swing_exit_override=u_ovr, arch="SWING_ONLY", prio_order=(fam,), **kw,
            )
            row_bps[f"{bps}bps"] = {
                "FULL": fe.compute_7metrics(res, "2020-08-24", "2026-12-01"),
                "ALIGNED": fe.compute_7metrics(res, "2021-01-04", "2026-11-27"),
                "IS": fe.compute_7metrics(res, "2020-08-24", "2024-12-31"),
                "OOS": fe.compute_7metrics(res, "2025-01-01", "2026-12-01"),
                "VAULT": fe.compute_7metrics(res, "2025-07-01", "2026-12-01"),
                "Y2026": fe.compute_7metrics(res, "2026-01-01", "2026-12-01"),
            }
        ablation_rows[lbl] = row_bps
        d = row_bps["30bps"]
        d50 = row_bps["50bps"]
        d120 = row_bps["120bps"]
        print(
            f"  {lbl:22s} | FULL@30={d['FULL']['mult']:6.2f}x(n={d['FULL']['n']:2d},wr={d['FULL']['wr_pct']:4.1f}%,mdd={d['FULL']['mdd_pct']:5.1f}%,ex3={d['FULL']['ex3_mult']:5.2f}x) "
            f"| IS={d['IS']['mult']:5.2f}x OOS={d['OOS']['mult']:5.2f}x VLT={d['VAULT']['mult']:5.2f}x "
            f"| @50={d50['FULL']['mult']:5.2f}x @120={d120['FULL']['mult']:5.2f}x | ALN@30={d['ALIGNED']['mult']:5.2f}x"
        )

    out_json = {
        "v33_parity": v3_parity,
        "e3_parity": {"exact_codes_dates": e3_same, "n_sim": int(len(tr3)), "n_ref": int(len(e3_ref))},
        "e2_parity": {"exact_codes_dates": e2_same, "n_sim": int(len(tr2)), "n_ref": int(len(e2_ref))},
        "compliance_and_timing": ablation_rows,
    }
    (dh.WORK_DIR / "step0_results.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[Step 0 Complete] Saved step0_results.json | Peak RSS={dh.rss_mb()} MB")


if __name__ == "__main__":
    main()
