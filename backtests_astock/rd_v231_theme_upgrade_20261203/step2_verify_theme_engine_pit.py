#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_verify_theme_engine_pit.py
1. Extract full PIT features via `theme_engine_v1_pit.ThemeEnginePIT` across:
   - 20cm (809 rows from rd038_master_cache)
   - fangong (3002 rows from pit_enriched_full)
   - high_official (62 rows from rd038_master_cache)
   - high_v5_119 (119 rows from v5_enriched_119)
   - ut_high (6 untriggered high rows from rd038_master_cache)
2. Verify feature parity vs Track 1 (`trades_with_mutual_feed.parquet`) and Track 2 (`pit_enriched_full.pkl`).
3. Run independent subprocess `--trunc-worker` at cutoff="2024-12-31" and prove `truncation_drift == 0.0`.
4. Smoke-test `evaluate_live_theme_bundle` on t0="2026-12-02", buy="2026-12-03" and time execution.
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SCRIPTS_DIR = SIM / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import theme_engine_v1_pit as te  # noqa: E402

RD38_PKL = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl"
T1_PARQ = SIM / "backtests_astock/rd_universal_theme_engine_20261203/_cache/trades_with_mutual_feed.parquet"
T2_FULL_PKL = SIM / "backtests_astock/rd_dynamic_theme_scorecards_20261203/_cache/pit_enriched_full.pkl"
V5_119_PKL = SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/v5_enriched_119.pkl"


def _load_input_pools(cutoff: str) -> dict[str, pd.DataFrame]:
    rd38 = pickle.load(open(RD38_PKL, "rb"))
    t2 = pickle.load(open(T2_FULL_PKL, "rb"))

    d20 = rd38["pools_ext"]["20cm"].copy()
    d20["c6"] = d20["code"].astype(str).str.zfill(6)
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20["sig_date"] = d20["sig_date"].astype(str).str[:10]
    d20["stack_c50"] = rd38["sc20_aligned"]["stack_c50_avg"]
    d20 = d20[d20["buy_date"] <= cutoff].reset_index(drop=True)

    fg = t2["pools"]["fangong"][[
        "t0_date", "buy_date", "exit_date_h5", "in_tape17", "in_union22", "is_live_holdout",
        "ticker", "code6", "name", "sw1", "sw2", "is_20cm", "M4_PureTape_Integer",
        "ret_h5", "p_gate", "amt_ratio20_t0",
    ]].copy()
    fg["c6"] = fg["code6"].astype(str).str.zfill(6)
    fg["t0_date"] = fg["t0_date"].astype(str).str[:10]
    fg["buy_date"] = fg["buy_date"].astype(str).str[:10]
    fg = fg[fg["buy_date"] <= cutoff].reset_index(drop=True)

    dhi = rd38["pools_ext"]["high"].copy()
    dhi["c6"] = dhi["code"].astype(str).str.zfill(6)
    dhi["buy_date"] = dhi["buy_date"].astype(str).str[:10]
    dhi["sc_v21"] = rd38["other5_variants"]["high"]["m1_causal_cold_drop40_t0"]["score"]
    dhi = dhi[dhi["buy_date"] <= cutoff].reset_index(drop=True)

    v5 = pd.read_pickle(V5_119_PKL).copy()
    v5["c6"] = v5["code"].astype(str).str.zfill(6)
    v5["buy_date"] = v5["buy_date"].astype(str).str[:10]
    v5 = v5[v5["buy_date"] <= cutoff].reset_index(drop=True)

    ut_hi = rd38["ut_full_raw"][rd38["ut_full_raw"]["strategy"] == "high"].copy()
    ut_hi["c6"] = ut_hi["code"].astype(str).str.zfill(6)
    ut_hi["buy_date"] = ut_hi["buy_date"].astype(str).str[:10]
    ut_hi = ut_hi[ut_hi["buy_date"] <= cutoff].reset_index(drop=True)

    return {"20cm": d20, "fangong": fg, "high": dhi, "high_v5_119": v5, "ut_high": ut_hi}


def _extract_all(cutoff: str) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    pools = _load_input_pools(cutoff)
    eng = te.ThemeEnginePIT(cutoff=cutoff, start_date="2020-08-24", live_mode=False)
    out = {}
    for key, df in pools.items():
        sig_col = "sig_date" if "sig_date" in df.columns else ("t0_date" if "t0_date" in df.columns else None)
        feats = eng.extract_features(df, code_col="c6", buy_col="buy_date", sig_col=sig_col)
        merged = pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
        if key == "20cm":
            merged["delta_thm"] = te.score_20cm_v231(merged)
        elif key == "fangong":
            merged["delta_thm"] = te.score_fangong_v231(merged)
        else:
            sc_col = "sc_v21" if "sc_v21" in merged.columns else ("sc4" if "sc4" in merged.columns else "score")
            hv = te.eval_high_v231(merged, base_score_col=sc_col)
            merged = pd.concat([merged, hv], axis=1)
        out[key] = merged
    print(f"[Extract cutoff={cutoff}] done in {time.time() - t0:.2f}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunc-worker", action="store_true")
    args = ap.parse_args()

    if args.trunc_worker:
        tr = _extract_all("2024-12-31")
        with open(CACHE_DIR / "pit_features_trunc2024.pkl", "wb") as f:
            pickle.dump(tr, f, protocol=pickle.HIGHEST_PROTOCOL)
        return

    # 1. Full extraction
    fl = _extract_all("2026-11-25")
    with open(CACHE_DIR / "pit_features_full.pkl", "wb") as f:
        pickle.dump(fl, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 2. Subprocess physical truncation extraction (isolated process!)
    subprocess.run([sys.executable, __file__, "--trunc-worker"], check=True)
    tr = pickle.load(open(CACHE_DIR / "pit_features_trunc2024.pkl", "rb"))

    # 3. Verify truncation_drift == 0.0 across ALL numeric & string columns!
    print("\n=== [GATE 1] PHYSICAL 2024-12-31 TRUNCATION DRIFT PROOF ===")
    feat_num_cols = [
        "pit_ok", "m1_zt_1d", "m1_early_turn_1d", "m1_big_yizi_1d", "m1_pion_sh_3d",
        "m2_sw2_flash_avail", "m2_sw2_heat_z60", "m2_sw2_ew_ret5", "m2_sw2_news_minus_px",
        "m3_best_ml_gap", "m4_t0_yizi_cnt", "m4_t1_peer_open_avg",
        "us_overnight_ret", "a2_us_s4_1d",
    ]
    feat_str_cols = ["lifecycle_stage", "peer_codes"]
    trunc_report: dict[str, Any] = {}
    for key in ("20cm", "fangong", "high", "high_v5_119", "ut_high"):
        df_t = tr[key].sort_values(["buy_date", "c6"]).reset_index(drop=True)
        df_f = fl[key][fl[key]["buy_date"] <= "2024-12-31"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
        assert len(df_t) == len(df_f), f"{key} len mismatch {len(df_t)} vs {len(df_f)}"
        max_diff = 0.0
        bad_cols = {}
        for c in feat_num_cols + (["delta_thm"] if "delta_thm" in df_t.columns else ["score_v231"]):
            a = df_t[c].to_numpy(float)
            b = df_f[c].to_numpy(float)
            both_nan = np.isnan(a) & np.isnan(b)
            d = np.where(both_nan, 0.0, np.abs(np.nan_to_num(a, nan=1e9) - np.nan_to_num(b, nan=1e9)))
            md = float(np.max(d)) if len(d) else 0.0
            max_diff = max(max_diff, md)
            if md > 0.0:
                bad_cols[c] = md
        str_mism = {c: int((df_t[c].astype(str) != df_f[c].astype(str)).sum()) for c in feat_str_cols}
        assert max_diff == 0.0 and all(v == 0 for v in str_mism.values()), f"{key} DRIFT: {bad_cols} {str_mism}"
        trunc_report[key] = {"n_is": int(len(df_t)), "max_abs_diff": max_diff, "str_mismatch": str_mism, "pass": True}
        print(f"  {key:12s}: n_is={len(df_t):4d}, max_abs_diff={max_diff:.1f}, str_mismatch={sum(str_mism.values())} [PASS]")

    # 4. Parity check vs Track 2 & Track 1
    print("\n=== [GATE 2] PARITY VS TRACK 1 & TRACK 2 ===")
    t2 = pickle.load(open(T2_FULL_PKL, "rb"))["pools"]
    t1 = pd.read_parquet(T1_PARQ)
    parity: dict[str, Any] = {}

    # 20cm vs T2
    m20 = fl["20cm"].merge(t2["20cm"][["buy_date", "c6", "m1_zt_1d", "m1_early_turn_1d", "m2_sw2_heat_z60", "m2_sw2_ew_ret5", "m4_t1_peer_open_avg"]], on=["buy_date", "c6"], suffixes=("", "_t2"))
    m20["delta_t2"] = te.score_20cm_v231(m20.rename(columns={
        "m1_zt_1d": "_drop1", "m1_early_turn_1d": "_drop2", "m2_sw2_heat_z60": "_drop3", "m2_sw2_ew_ret5": "_drop4", "m4_t1_peer_open_avg": "_drop5",
    }).assign(
        m1_zt_1d=m20["m1_zt_1d_t2"], m1_early_turn_1d=m20["m1_early_turn_1d_t2"],
        m2_sw2_heat_z60=m20["m2_sw2_heat_z60_t2"], m2_sw2_ew_ret5=m20["m2_sw2_ew_ret5_t2"],
        m4_t1_peer_open_avg=m20["m4_t1_peer_open_avg_t2"],
    ))
    diff20 = int((m20["delta_thm"] != m20["delta_t2"]).sum())
    parity["20cm_vs_t2_score_diff_cnt"] = diff20
    print(f"  20cm vs T2 score mismatches: {diff20}/{len(m20)}")

    # Fangong vs T2
    mfg = fl["fangong"].merge(t2["fangong"][["t0_date", "c6" if "c6" in t2["fangong"].columns else "code6", "m1_zt_1d", "m1_big_yizi_1d", "m2_sw2_news_minus_px", "m3_best_ml_gap", "m4_t0_yizi_cnt"]].rename(columns={"code6": "c6"}), on=["t0_date", "c6"], suffixes=("", "_t2"))
    mfg["delta_t2"] = te.score_fangong_v231(mfg.assign(
        m1_zt_1d=mfg["m1_zt_1d_t2"], m1_big_yizi_1d=mfg["m1_big_yizi_1d_t2"],
        m2_sw2_news_minus_px=mfg["m2_sw2_news_minus_px_t2"], m3_best_ml_gap=mfg["m3_best_ml_gap_t2"],
        m4_t0_yizi_cnt=mfg["m4_t0_yizi_cnt_t2"],
    ))
    difffg = int((mfg["delta_thm"] != mfg["delta_t2"]).sum())
    parity["fangong_vs_t2_score_diff_cnt"] = difffg
    print(f"  fangong vs T2 score mismatches: {difffg}/{len(mfg)}")

    # High vs T1 & T2
    t1_119 = t1[t1["pool"] == "high_v5_119"][["buy_date", "code6", "lifecycle_stage", "us_overnight_ret", "a2_us_s4_1d"]].rename(columns={"code6": "c6"})
    mh1 = fl["high_v5_119"].merge(t1_119, on=["buy_date", "c6"], suffixes=("", "_t1"))
    early_diff = int(((mh1["lifecycle_stage"] == "Early_Launch_D1_D3") != (mh1["lifecycle_stage_t1"] == "Early_Launch_D1_D3")).sum())
    us1_ok = (mh1["us_overnight_ret"].fillna(0.0) < -0.03) | (mh1["a2_us_s4_1d"].fillna(0.0) < -0.03)
    us1_t1 = (mh1["us_overnight_ret_t1"].fillna(0.0) < -0.03) | (mh1["a2_us_s4_1d_t1"].fillna(0.0) < -0.03)
    us_diff = int((us1_ok != us1_t1).sum())
    parity["high_v5_119_early_diff"] = early_diff
    parity["high_v5_119_us_veto_diff"] = us_diff
    print(f"  high_v5_119 vs T1: early_diff={early_diff}/{len(mh1)}, us_veto_diff={us_diff}/{len(mh1)}")

    # 5. Live dry-run timing smoke test on 2026-12-02 -> 2026-12-03
    print("\n=== [GATE 3] LIVE DRY-RUN TIMING SMOKE TEST (t0=2026-12-02 -> buy=2026-12-03) ===")
    t_lv = time.time()
    live_res = te.evaluate_live_theme_bundle(
        t0_date="2026-12-02",
        buy_date="2026-12-03",
        cands_20cm=[{"code": "300001", "score": 82.0}],
        cands_fangong=[{"code": "300059", "score": 78.0}],
        cands_high=[{"code": "600000", "score": 90.0}],
        live_open_map={"300001": -0.045},
    )
    lv_sec = round(time.time() - t_lv, 3)
    print(f"  Live bundle elapsed: {lv_sec:.3f}s | degradations={live_res['degradations']}")

    rep = {"truncation_proof": trunc_report, "parity": parity, "live_smoke": {"elapsed_sec": lv_sec, "degradations": live_res["degradations"]}}
    (OUT_DIR / "step2_pit_verification.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
