#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_standalone_mirrors.py — Module 1:
  1. Assert 100% bit-for-bit engine parity vs V23.0 (282 trades, dr_v23.npy), V22.0 (277 trades), E3 (48 trades), E2 (85 trades).
  2. Compute unified 10-strategy standalone forward mirrors on V23 5Y window (2021-11-16..2026-11-16, T=1212)
     + OOS 24-26 + VAULT 25H2-26 + E3/E2 Full Modern (2020-08-24..2026-12-01, year-by-year 2021..2026).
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

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
V23_CACHE_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline")
E3_NAV_CSV = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/e3_human_r2/forward_mirror_daily_nav.csv")
E2_NAV_CSV = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/e2_human_r2/front_sight_daily_nav_r2.csv")

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402


def main() -> None:
    t0 = time.time()
    px = pickle.load(open(CACHE_DIR / "px_compact_full.pkl", "rb"))
    v23_pools = pickle.load(open(CACHE_DIR / "v23_pools_full.pkl", "rb"))
    e3_cand = pd.read_parquet(CACHE_DIR / "e3_cand_full.parquet")
    e2_cand = pd.read_parquet(CACHE_DIR / "e2_cand_full.parquet")

    cal_5y = v23_pools["cal_5y"]
    cal_5y_arr = np.array(cal_5y, dtype="<U10")
    cal_mod = px["cal"]
    cal_mod_arr = np.array(cal_mod, dtype="<U10")

    bench5 = pd.read_parquet(V23_CACHE_DIR / "cal_benchmarks.parquet")
    c300_5y = bench5["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    c1k_5y = bench5["csi1000_cc_ret"].fillna(0.0).to_numpy(np.float64)
    dr_v23_ref = np.load(V23_CACHE_DIR / "dr_v23.npy")
    dr_v22_ref = np.load(V23_CACHE_DIR / "dr_v22.npy")

    # 1. Parity checks
    print("[Step 1.1] Verifying exact engine parity vs V22, V23, E3, E2...", flush=True)
    res_v22 = sim.run_ten_strategy_single_slot(cal_5y, px, v23_pools, allowed_v23={"3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5"})
    res_v23 = sim.run_ten_strategy_single_slot(cal_5y, px, v23_pools, allowed_v23=set(sim.V23_STRATS))
    v22_diff = float(np.max(np.abs(res_v22["dr"] - dr_v22_ref)))
    v23_diff = float(np.max(np.abs(res_v23["dr"] - dr_v23_ref)))
    print(f"  V22 parity: n={len(res_v22['trades_df'])} (ref 277), max_dr_diff={v22_diff:.2e}")
    print(f"  V23 parity: n={len(res_v23['trades_df'])} (ref 282), max_dr_diff={v23_diff:.2e}")
    assert len(res_v22["trades_df"]) == 277 and v22_diff < 1e-10
    assert len(res_v23["trades_df"]) == 282 and v23_diff < 1e-6

    # E3 & E2 full modern parity
    res_e3_mod = sim.run_ten_strategy_single_slot(cal_mod, px, v23_pools, e3_cand=e3_cand, allowed_v23=set(), e3_fee_bps=50.0)
    res_e2_mod = sim.run_ten_strategy_single_slot(cal_mod, px, v23_pools, e2_cand=e2_cand, allowed_v23=set(), e2_fee_bps=30.0)
    e3_ref_nav = pd.read_csv(E3_NAV_CSV)
    e2_ref_nav = pd.read_csv(E2_NAV_CSV)
    e3_diff = float(np.max(np.abs(res_e3_mod["dr"] - e3_ref_nav["s1_daily_ret_50bps"].to_numpy(float))))
    e2_diff = float(np.max(np.abs(res_e2_mod["dr"] - e2_ref_nav["ret_30bps"].to_numpy(float))))
    print(f"  E3 Full Modern parity (50bps): n={len(res_e3_mod['trades_df'])} (ref 48), mult={np.prod(1+res_e3_mod['dr']):.4f}x, max_dr_diff={e3_diff:.2e}")
    print(f"  E2 Full Modern parity (30bps): n={len(res_e2_mod['trades_df'])} (ref 85), mult={np.prod(1+res_e2_mod['dr']):.4f}x, max_dr_diff={e2_diff:.2e}")
    assert len(res_e3_mod["trades_df"]) == 48 and e3_diff < 1e-6
    assert len(res_e2_mod["trades_df"]) == 85 and e2_diff < 1e-6

    # 2. Compute all 10 standalone mirrors on unified V23 5Y window (2021-11-16..2026-11-16)
    print("[Step 1.2] Computing unified 10-strategy standalone mirrors (2021-11-16..2026-11-16)...", flush=True)
    specs_5y = [
        ("3to4", "三进四 V4.1+P2+DirA (30bps)", {"3to4"}, None, None, 50.0, 30.0),
        ("high", "高标首阴 V5.1 (30bps)", {"high"}, None, None, 50.0, 30.0),
        ("pry", "超跌撬板 V2.1+P2 (30bps)", {"pry"}, None, None, 50.0, 30.0),
        ("2to3", "二进三 V2.1 (30bps)", {"2to3"}, None, None, 50.0, 30.0),
        ("1to2", "一进二 V20 (30bps)", {"1to2"}, None, None, 50.0, 30.0),
        ("20cm", "20cm深水低开 V1.1_S82 (30bps)", {"20cm"}, None, None, 50.0, 30.0),
        ("4to5", "四进五 SJ114_DtDefer (30bps)", {"4to5"}, None, None, 50.0, 30.0),
        ("jiushi", "反攻 M4 Top3 等权独立17波 (30bps)", {"jiushi"}, None, None, 50.0, 30.0),
        ("E3_50bps", "E3_20cm_Ignite (50bps标准)", set(), e3_cand, None, 50.0, 30.0),
        ("E3_30bps", "E3_20cm_Ignite (30bps同费对照)", set(), e3_cand, None, 30.0, 30.0),
        ("E2_30bps", "E2_Monster_Wave2 (30bps标准)", set(), None, e2_cand, 50.0, 30.0),
        ("E2_50bps", "E2_Monster_Wave2 (50bps对照)", set(), None, e2_cand, 50.0, 50.0),
        ("V23_BASE", "现役V23.0八策略合体基准 (30bps)", set(sim.V23_STRATS), None, None, 50.0, 30.0),
    ]

    standalone_5y: dict[str, Any] = {}
    standalone_dr_5y: dict[str, np.ndarray] = {}
    for key, label, av23, e3c, e2c, b3, b2 in specs_5y:
        sr = sim.run_ten_strategy_single_slot(
            cal_5y, px, v23_pools, e3_cand=e3c, e2_cand=e2c,
            allowed_v23=av23, v23_fee_mode="030", e3_fee_bps=b3, e2_fee_bps=b2,
        )
        standalone_dr_5y[key] = sr["dr"]
        w_res = {}
        for wn, lo, hi, ex9 in met.WINS_5Y:
            w_res[wn] = met.eval_window_metrics(
                sr["dr"], cal_5y_arr, c300_5y, c1k_5y, sr["trades_df"],
                lo, hi, ex924=ex9, dr_v23=dr_v23_ref, hold_mask=sr["hold_mask"],
                trade_segs=sr["trade_segs"],
            )
        standalone_5y[key] = {"label": label, "windows": w_res}

    # E3 & E2 sliced from full modern curve onto 5Y (checking carry-over trade difference)
    m5y_on_mod = (cal_mod_arr >= "2021-11-16") & (cal_mod_arr <= "2026-11-16")
    e3_sliced_5y = round(float(np.prod(1.0 + res_e3_mod["dr"][m5y_on_mod])), 4)
    e2_sliced_5y = round(float(np.prod(1.0 + res_e2_mod["dr"][m5y_on_mod])), 4)

    # 3. E3 & E2 Full Modern (2020-08-24..2026-12-01) including year-by-year 2021..2026
    standalone_modern: dict[str, Any] = {}
    for key, label, res_m in [
        ("E3_50bps", "E3_20cm_Ignite (50bps 全现代)", res_e3_mod),
        ("E3_30bps", "E3_20cm_Ignite (30bps 全现代)", sim.run_ten_strategy_single_slot(cal_mod, px, v23_pools, e3_cand=e3_cand, allowed_v23=set(), e3_fee_bps=30.0)),
        ("E2_30bps", "E2_Monster_Wave2 (30bps 全现代)", res_e2_mod),
        ("E2_50bps", "E2_Monster_Wave2 (50bps 全现代)", sim.run_ten_strategy_single_slot(cal_mod, px, v23_pools, e2_cand=e2_cand, allowed_v23=set(), e2_fee_bps=50.0)),
    ]:
        w_m = {}
        for wn, lo, hi, ex9 in met.WINS_MODERN:
            w_m[wn] = met.eval_window_metrics(
                res_m["dr"], cal_mod_arr, px["csi300_ret"], px["csi1000_ret"],
                res_m["trades_df"], lo, hi, ex924=ex9, hold_mask=res_m["hold_mask"],
                trade_segs=res_m["trade_segs"],
            )
        standalone_modern[key] = {"label": label, "windows": w_m}

    # Print clean summary table
    print("\n=== MODULE 1: TEN-STRATEGY STANDALONE MIRROR (2021-11-16 .. 2026-11-16, T=1212) ===")
    rows = []
    for k in ("3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5", "jiushi", "E3_50bps", "E3_30bps", "E2_30bps", "E2_50bps", "V23_BASE"):
        w = standalone_5y[k]["windows"]["FULL_5Y"]
        w3 = standalone_5y[k]["windows"]["OOS_24_26"]
        wv = standalone_5y[k]["windows"]["VAULT_25H2_26"]
        rows.append({
            "Strat": k, "n": w["n"], "WR%": w["wr_pct"], "Mean%": w["mean_pct"], "Med%": w["med_pct"],
            "PLR": w["plr"], "Hold": w["avg_hold"], "Eff%/d": w["daily_eff_pct"],
            "5Y_Mult": w["nav"], "ex3": w["ex3_mult"], "MDD%": w["mdd_pct"],
            "Sharpe": w["sharpe"], "Calmar": w["calmar"], "CorrV23": w["corr_v23"],
            "OOS24_26": w3["nav"], "VAULT": wv["nav"],
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"  [Note] Sliced from Full-Modern curve onto 5Y: E3_50bps={e3_sliced_5y:.4f}x, E2_30bps={e2_sliced_5y:.4f}x")

    print("\n=== E3 & E2 FULL MODERN YEARLY (2020-08-24 .. 2026-12-01) ===")
    for k in ("E3_50bps", "E2_30bps"):
        wm = standalone_modern[k]["windows"]
        pts = [f"{y}:{wm[y]['nav']:.2f}x(n={wm[y]['n']},wr={wm[y]['wr_pct']:.0f}%)" for y in ("Y2021", "Y2022", "Y2023", "Y2024_EX924", "Y2025", "Y2026")]
        f = wm["FULL_MODERN"]
        print(f"  {k:10s}: FULL={f['nav']:.2f}x(n={f['n']},wr={f['wr_pct']:.1f}%,mdd={f['mdd_pct']:.1f}%,sh={f['sharpe']:.2f},cal={f['calmar']:.2f}) | " + " ".join(pts))

    out = {
        "parity": {"v22_max_diff": v22_diff, "v23_max_diff": v23_diff, "e3_max_diff": e3_diff, "e2_max_diff": e2_diff},
        "e3_sliced_5y_mult": e3_sliced_5y,
        "e2_sliced_5y_mult": e2_sliced_5y,
        "standalone_5y": met.sanitize_json(standalone_5y),
        "standalone_modern": met.sanitize_json(standalone_modern),
    }
    (CACHE_DIR / "step1_standalone_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(CACHE_DIR / "step1_standalone_dr_5y.pkl", "wb") as f:
        pickle.dump(standalone_dr_5y, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step 1 COMPLETE in {time.time() - t0:.2f}s]", flush=True)


if __name__ == "__main__":
    main()
