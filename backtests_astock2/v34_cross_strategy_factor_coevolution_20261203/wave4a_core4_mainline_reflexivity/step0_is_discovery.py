#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_is_discovery.py — Strictly IS + VAL_EX924 (<= 2025-06-30) Table 2 Factor Discovery.
ZERO VAULT ACCESS. Never reads any *_vault.parquet file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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

import table2_pit_bridge as t2b  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402


def compute_fwd_ret_from_hub(df: pd.DataFrame, hub: dict[str, Any], h_days: int) -> np.ndarray:
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ao, ac = hub["ao"], hub["ac_ff"]
    fwd = np.full(len(df), np.nan, dtype=np.float64)
    for i, r in enumerate(df[["date", "ticker"]].itertuples(index=False)):
        ts = d2i.get(str(r[0]), -1)
        m = t2m.get(str(r[1]), -1)
        if ts >= 0 and m >= 0 and ts + h_days < T:
            p0, p1 = float(ao[ts + 1, m]), float(ac[ts + h_days, m])
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                fwd[i] = p1 / p0 - 1.0 - 0.0030
    return fwd


def scan_factors(df: pd.DataFrame, fwd: np.ndarray, cols: list[str], mask: np.ndarray) -> list[dict[str, Any]]:
    sub_f = fwd[mask]
    ok_f = np.isfinite(sub_f)
    res = []
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)[mask]
        m = ok_f & np.isfinite(v)
        if m.sum() < 20:
            continue
        x, y = v[m], sub_f[m]
        if np.std(x) < 1e-12:
            continue
        ic = float(spearmanr(x, y).statistic)
        if not np.isfinite(ic):
            continue
        # Top vs bottom spread (or binary 1 vs 0 if <=2 unique values)
        uniq = np.unique(x)
        if len(uniq) <= 2:
            hi = y[x > 0.5]
            lo = y[x <= 0.5]
            sp_bp = (float(hi.mean()) - float(lo.mean())) * 1e4 if (len(hi) >= 3 and len(lo) >= 3) else 0.0
            n_hi = int(len(hi))
        else:
            q20, q80 = np.quantile(x, 0.2), np.quantile(x, 0.8)
            hi = y[x >= q80]
            lo = y[x <= q20]
            sp_bp = (float(hi.mean()) - float(lo.mean())) * 1e4 if (len(hi) >= 3 and len(lo) >= 3) else 0.0
            n_hi = int(len(hi))
        res.append({"col": c, "n": int(m.sum()), "n_hi": n_hi, "ic": round(ic, 4), "spread_bp": round(sp_bp, 1)})
    res.sort(key=lambda z: -abs(z["ic"]))
    return res


def main() -> None:
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    ctx = t2b.load_table2_context("2026-12-02")

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    v3_dfs = {}
    all_c = set()
    raw_iv = {}
    for fam in ("S1", "S2", "S3", "S4"):
        df = pd.read_parquet(t2b.W2B_CACHE / f"pool_{fam.lower()}_isval.parquet")
        df = df[df["date"].astype(str) <= "2025-06-30"].copy()
        raw_iv[fam] = df
        all_c.update(df["ticker"].astype(str).str[:6].tolist())
    t1_df = t2b.load_table1_for_candidates(all_c, "2025-06-30")
    for fam in ("S1", "S2", "S3", "S4"):
        v3_dfs[fam] = t2b.attach_table2_features(raw_iv[fam], ctx, t1_df=t1_df)
    tags = eng.load_mapped_tags(hub, v3_dfs)

    # Add stacked base scores
    v3_dfs["S1"]["sc_base"] = pd.to_numeric(v3_dfs["S1"]["sc_C_sector_leader"], errors="coerce")
    v3_dfs["S2"]["sc_base"] = harn.score_from_terms(v3_dfs["S2"], "sc_orig", s2_t, 1.0)
    v3_dfs["S3"]["sc_base_orig"] = pd.to_numeric(v3_dfs["S3"]["score"], errors="coerce")
    v3_dfs["S3"]["sc_base_2a"] = harn.score_from_terms(v3_dfs["S3"], "score", s3_t, 1.0)
    v3_dfs["S4"]["sc_base_orig"] = pd.to_numeric(v3_dfs["S4"]["orig_sc"], errors="coerce")
    v3_dfs["S4"]["sc_base_2b"] = harn.score_from_terms(v3_dfs["S4"], "orig_sc", s4_t, 1.0)

    t2_cols = [c for c in v3_dfs["S1"].columns if c.startswith(("t2_", "t1_"))]
    summary = {}

    for fam, h_days, sc_col, thr in [
        ("S1", 40, "sc_base", 125.0),
        ("S2", 10, "sc_base", 91.0),
        ("S3", 10, "sc_base_orig", 118.0),
        ("S3", 10, "sc_base_2a", 118.0),
        ("S4", 20, "sc_base_orig", 118.0),
        ("S4", 20, "sc_base_2b", 118.0),
    ]:
        df = v3_dfs[fam]
        fwd = compute_fwd_ret_from_hub(df, hub, h_days)
        ds = df["date"].astype(str).to_numpy()
        m_is = ds <= "2023-12-31"
        m_val = (ds >= "2024-01-01") & (~((ds >= "2024-09-24") & (ds <= "2024-10-10")))
        if fam == "S4" and "orig_pass_gate" in df.columns:
            pg = df["orig_pass_gate"].to_numpy(bool)
            m_is &= pg
            m_val &= pg
        sc_v = pd.to_numeric(df[sc_col], errors="coerce").to_numpy(float)
        m_near_is = m_is & (sc_v >= thr - 3.0)
        m_near_iv = (m_is | m_val) & (sc_v >= thr - 3.0)

        top_is_all = scan_factors(df, fwd, t2_cols, m_is)[:25]
        top_is_near = scan_factors(df, fwd, t2_cols, m_near_is)[:25]
        top_iv_near = scan_factors(df, fwd, t2_cols, m_near_iv)[:25]

        # Check specific prompt focus cols
        focus_cols = [
            "t2_bsub_t4", "t2_sw2_t4", "t2_dual_t4", "t2_bsub_t4_nb", "t2_dual_t4_nb",
            "t2_la_bsub_t4", "t2_la_sw2_t4", "t2_la_dual_t4",
            "t2_bsub_q1", "t2_bsub_q2", "t2_bsub_q1q2", "t2_bsub_q3", "t2_any_q3_pure", "t2_bsub_q4",
            "t2_la_bsub_q1q2", "t2_la_any_q3_pure", "t2_q1q2_nobrk", "t2_any_q1q2_nobrk",
            "t2_bsub_waves10", "t2_max_waves10", "t2_bsub_reg5d", "t2_max_reg5d",
            "t2_bsub_brk", "t2_any_brk", "t2_bsub_rot_vel", "t2_bsub_diff5",
            "t2_bsub_bcn08", "t2_max_bcn08", "t2_bsub_spiral", "t2_max_spiral",
            "t2_bsub_zt2", "t2_bsub_bc_net", "t2_bsub_us_dec", "t2_max_us_dec",
            "t2_bsub_us_ret1", "t2_sw2_us_ret1", "t2_sw2_ext_yizi_sh", "t2_sw2_other_top1_r1",
            "t2_scis_t4", "t2_scis_t2", "t2_scis_sp2", "t2_bsub_trans_q2_q1", "t2_bsub_q1_streak",
            "t2_bsub_trans_q1_q34", "t2_bsub_broker_z60", "t2_bsub_ex10_prior",
        ]
        fc_is = {x["col"]: x for x in scan_factors(df, fwd, focus_cols, m_is)}
        fc_iv_near = {x["col"]: x for x in scan_factors(df, fwd, focus_cols, m_near_iv)}

        key = f"{fam}_{sc_col}"
        print(f"\n=== [{key}] IS_n={m_is.sum()} | IS_near={m_near_is.sum()} | IV_near={m_near_iv.sum()} ===")
        print("  Top IS (full pool):")
        for x in top_is_all[:10]:
            print(f"    {x['col']:24s} n={x['n']:5d} ic={x['ic']:+.4f} sp={x['spread_bp']:+7.1f}bp")
        print("  Top IV (near thr-3):")
        for x in top_iv_near[:12]:
            print(f"    {x['col']:24s} n={x['n']:5d} n_hi={x['n_hi']:4d} ic={x['ic']:+.4f} sp={x['spread_bp']:+7.1f}bp")
        print("  Focus cols (IV near thr-3):")
        for c in focus_cols:
            if c in fc_iv_near:
                x = fc_iv_near[c]
                xi = fc_is.get(c, {})
                print(f"    {c:24s} | IV_near(n={x['n']:4d},hi={x['n_hi']:4d}): ic={x['ic']:+.4f} sp={x['spread_bp']:+7.1f}bp | IS_all: ic={xi.get('ic',0):+.4f} sp={xi.get('spread_bp',0):+6.1f}bp")
        summary[key] = {"top_is_all": top_is_all, "top_is_near": top_is_near, "top_iv_near": top_iv_near}

    # Inspect actual IS+VAL simulated trades of S1, S2_2B, S3_0, S3_2A, S4_0, S4_2B with their Table 2 values!
    print("\n=== INSPECT ACTUAL IS+VAL SIMULATED TRADES WITH TABLE 2 CONTEXT ===")
    th_base = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    for fam, col, thr in [("S1","sc_base",125.0), ("S2","sc_base",91.0), ("S3","sc_base_orig",118.0), ("S3","sc_base_2a",118.0), ("S4","sc_base_orig",118.0), ("S4","sc_base_2b",118.0)]:
        q = {fam: w2be.build_fam_queue(v3_dfs[fam], fam, hub, col, thr, end_cutoff="2025-06-30")}
        sim = run_strict_sim(hub, siphon, q, tags, None, (fam,), "2021-01-04", "2025-06-30", 30.0, "fusion", th_base, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
        tr = sim["trades"]
        m_is = w3e.slice_7metrics(sim, "2021-01-04", "2023-12-31")
        m_vx = w3e.slice_7metrics(sim, "2024-01-01", "2025-06-30", exclude_924=True)
        print(f"  [{fam}:{col}] IS={m_is['mult']:.3f}x({m_is['n']}t) VALex={m_vx['mult']:.3f}x({m_vx['n']}t)")
        if fam in ("S1", "S4"):
            tr_m = tr.merge(v3_dfs[fam], left_on=["signal_date", "ticker"], right_on=["date", "ticker"], how="left")
            for idx_r, r in tr_m.iterrows():
                print(f"    {r['entry_date']} {r['ticker']} {str(r['name'])[:6]:6s} ret={r['ret_pct']:+6.2f}% sc={r['score']:.1f} | bsub_t4={r['t2_bsub_t4']:.1f} dual_t4={r['t2_dual_t4']:.1f} Q1={int(r['t2_bsub_q1'])} Q2={int(r['t2_bsub_q2'])} Q3p={int(r['t2_any_q3_pure'])} Q4={int(r['t2_bsub_q4'])} brk={int(r['t2_any_brk'])} reg={int(r['t2_max_reg5d'])} wv={int(r['t2_max_waves10'])} ex10={r['t2_bsub_ex10_prior']*100:+.1f}% us_dec={int(r['t2_max_us_dec'])} us_r1={r['t2_sw2_us_ret1']*100:+.2f}%")

    (W4_DIR / "_cache/step0_isval_discovery.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Step 0 Done] RSS={eng.rss_mb()} MB")


if __name__ == "__main__":
    main()
