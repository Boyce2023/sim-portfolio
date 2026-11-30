#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_double_audit_and_trunc_proof.py
V4-S3-STAGE8_GRAND_SEAL — Step 3: Independent First-Layer Double Audit & 2024-12-31 Truncation Proof.

Executes in clean memory-isolated phases (`peak_RSS < 1.8 GB` in every subprocess):
  Phase 1 (--phase trunc):
    - Rebuilds `_tmp_sig_20241231.parquet` with `cutoff_date='2024-12-31'` in isolated worker (`--phase trunc_sig`)
    - Verifies `sig_max_abs_diff == 0.0` vs `_cache_s3_v4_signals.parquet` on all `date <= '2024-12-31'`
    - Runs truncated `S3_V4_FINAL_SEALED` on `S3PanelStore(cutoff='2024-12-31')` & `macro(cutoff='2024-12-31')`
    - Asserts `max_abs_diff == 0.0` (across signals, scores, pre-12/31 closed ret, and daily NAV up to `2024-12-30`)
      and `trade_mismatches == 0` -> writes `trunc_20241231_proof_s3_final.json`.
  Phase 2 (--phase wf_plateau):
    - Executes real 16-point parameter +/-20% Plateau perturbations around `S3_V4_FINAL_SEALED` -> `_s3_v4_plateau_grid.csv`
    - Executes real strictly-causal `2019->2026` annual rolling Walk-Forward (`mu in [0.80, 0.90, 1.00, 1.10, 1.20]`)
      where `fit_fn(Y-1)` observes ONLY `<= (Y-1)-12-31` and `eval_fn(Y)` blindly evaluates year `Y` -> `_s3_v4_wf_cache.json`
    - Runs Wave 10A cooling-valve explicit ablation (`CX_W10A` vs `CX_ONLY`) -> `_s3_v4_valve_ablation.json`
  Phase 3 (--phase audit):
    - Runs `s3_final_redteam_gatekeeper.py` (all 9 gates `G1..G9`) -> `S3_V4_FINAL_SEALED_redteam_gatekeeper.json`
    - Runs `v4_universal_double_audit.run_double_audit` (all 6 mandatory modules including real WF + +/-20% plateau + trunc)
      -> `_s3_v4_universal_audit_sealed.json` & `_s3_v4_universal_audit_report.md`
    - Writes unified `s3_v4_double_audit_verdict.json`, asserting `0 BLOCK` & `PASS`!

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import copy
import gc
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S3_ROOT = REFINERY / "s3_maintrend_leader"
W1_DIR = S3_ROOT / "w1_s3_base_and_gatekeeper"
W567A_DIR = S3_ROOT / "w567a_entry_exit_macro_grid"
SEAL_DIR = S3_ROOT / "s3_v4_final_seal"
AUDIT_DIR = REFINERY / "shared_audit_engine"

for p_ins in (str(W1_DIR), str(W567A_DIR), str(SEAL_DIR), str(AUDIT_DIR)):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from s3_pit_hygiene import assert_no_forbidden_imports  # noqa: E402
from s3_exit_engine_v4 import E6Config, S3PanelStore  # noqa: E402
import w567a_core as wc  # noqa: E402
import s3_v4_seal_engine as eng  # noqa: E402

assert_no_forbidden_imports()


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def _load_bundle() -> dict:
    return json.loads((SEAL_DIR / "_s3_v4_sealed_configs.json").read_text(encoding="utf-8"))


def _make_policy_from_spec(
    sp: dict,
    w_vec: np.ndarray,
    e6_ov: dict | None = None,
    entry_ov: dict | None = None,
) -> wc.SimPolicy:
    eo = e6_ov or {}
    no = entry_ov or {}
    e6 = E6Config(
        mode="E6_STAGED_V4",
        max_hold_days=int(eo.get("max_hold_days", sp.get("max_hold_days", 120))),
        early_stop_pct=float(eo.get("early_stop_pct", 0.12)),
        early_stop_gain_cap=float(eo.get("early_stop_gain_cap", 0.15)),
        trim_gain_thresh=float(eo.get("trim_gain_thresh", 0.40)),
        enable_early_stop=True,
        enable_terminal_exits=True,
        enable_pm_cut=True,
        enable_fund_cracks=True,
        enable_heavy_ma30=True,
        enable_staged_trim=True,
        enable_xq_p95_trim=False,
        enable_washout_shield=True,
        enable_ma60_floor=False,
        one_way_bps=30.0,
    )
    return wc.SimPolicy(
        config_id=str(sp.get("config_id", "S3_V4")),
        e6_cfg=e6,
        exit_style="E6",
        entry_mode="OPEN_SWEET",
        sweet_lo=float(no.get("sweet_lo", -0.02)),
        sweet_hi_10cm=float(no.get("sweet_hi_10cm", 0.02)),
        sweet_hi_20cm=float(no.get("sweet_hi_20cm", 0.04)),
        max_slots=int(sp.get("max_slots", 5)),
        max_sw2_cap=int(sp.get("max_sw2_cap", 1)),
        max_super_cap=0,
        swap_mode="NONE",
        apr_veto_col="",
        entry_weight_vec=w_vec,
        valve_force_exit_mode="NONE",
    )


def _run_bundle_sim(
    bundle: dict,
    store: S3PanelStore,
    sig_df: pd.DataFrame,
    w_vec: np.ndarray,
    max_t: int | None = None,
    ra_override: dict | None = None,
    rb_override: dict | None = None,
    w_a_override: float | None = None,
    e6_ov_a: dict | None = None,
    e6_ov_b: dict | None = None,
    entry_ov: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if bundle["architecture"] == "DUAL_RAIL":
        ra = ra_override or bundle["rail_a_spec"]
        rb = rb_override or bundle["rail_b_spec"]
        w_a = float(w_a_override if w_a_override is not None else bundle["w_rail_a"])
        bda = eng.build_by_day_v4(
            sig_df, store, ra["weights"],
            require_bull_align=ra.get("require_bull_align", True),
            ks_mode=ra.get("ks_mode", "HYGIENE4"),
            score_min=ra.get("score_min", 0.0),
            alt21_weight=ra.get("alt21_weight", 0.0),
        )
        bdb = eng.build_by_day_v4(
            sig_df, store, rb["weights"],
            require_bull_align=rb.get("require_bull_align", True),
            ks_mode=rb.get("ks_mode", "FULL_PIT"),
            score_min=rb.get("score_min", 0.0),
            alt21_weight=rb.get("alt21_weight", 0.0),
        )
        pa_pol = _make_policy_from_spec(ra, w_vec, e6_ov=e6_ov_a, entry_ov=entry_ov)
        pb_pol = _make_policy_from_spec(rb, w_vec, e6_ov=e6_ov_b, entry_ov=entry_ov)
        la, da, na = eng.simulate_s3_v4(store, bda, pa_pol, max_t=max_t)
        lb, db, nb = eng.simulate_s3_v4(store, bdb, pb_pol, max_t=max_t)
        return eng.blend_dual_rail_v4(la, da, na, lb, db, nb, w_a, "S3_V4_FINAL_SEALED")
    sp = ra_override or bundle["single_spec"]
    bd = eng.build_by_day_v4(
        sig_df, store, sp["weights"],
        require_bull_align=sp.get("require_bull_align", True),
        ks_mode=sp.get("ks_mode", "HYGIENE4"),
        score_min=sp.get("score_min", 0.0),
        alt21_weight=sp.get("alt21_weight", 0.0),
    )
    pol = _make_policy_from_spec(sp, w_vec, e6_ov=e6_ov_a, entry_ov=entry_ov)
    return eng.simulate_s3_v4(store, bd, pol, max_t=max_t)


def phase_trunc_sig() -> None:
    tmp_parq = SEAL_DIR / "_tmp_sig_20241231.parquet"
    if tmp_parq.exists():
        tmp_parq.unlink()
    eng.build_s3_v4_signal_cache(tmp_parq, cutoff_date="2024-12-31")


def phase_trunc() -> None:
    t0 = time.time()
    tmp_parq = SEAL_DIR / "_tmp_sig_20241231.parquet"
    full_parq = SEAL_DIR / "_cache_s3_v4_signals.parquet"
    if (not tmp_parq.exists()) or (tmp_parq.stat().st_mtime < full_parq.stat().st_mtime):
        subprocess.run(
            ["nice", "-n", "10", sys.executable, __file__, "--phase", "trunc_sig"],
            env=_sub_env(), check=True,
        )

    sig_full = pd.read_parquet(full_parq)
    sig_full = sig_full[sig_full["date"] <= "2024-12-31"].sort_values(["date", "ticker"]).reset_index(drop=True)
    sig_24 = pd.read_parquet(tmp_parq).sort_values(["date", "ticker"]).reset_index(drop=True)
    assert len(sig_full) == len(sig_24), f"Signal count mismatch: full={len(sig_full)} vs trunc={len(sig_24)}"
    assert (sig_full["date"] == sig_24["date"]).all() and (sig_full["ticker"] == sig_24["ticker"]).all()

    chk_cols = [
        "ks_hard_full", "ks_hard_fund", "ks_hygiene_4",
        "p_l0_bull", "p_l0_all", "r_amt20",
        "p_w2a_inflect", "p_w2a_ballast", "p_w2a_sweet",
        "p_w2b_core10y", "p_w2b_alt21", "p_nl_bell10y", "p_syn_pair3",
        "p_ath", "p_crack_shield", "p_pair_s70_g33", "p_tri_g3a", "p_tri_g3b", "p_tri_twp",
    ]
    sig_max_diff = 0.0
    for c in chk_cols:
        d = float(np.max(np.abs(sig_full[c].to_numpy(np.float64) - sig_24[c].to_numpy(np.float64))))
        sig_max_diff = max(sig_max_diff, d)
    assert sig_max_diff == 0.0, f"Signal/pillar 2024-12-31 diff {sig_max_diff} != 0.0"
    del sig_full
    gc.collect()
    print(f"[Trunc Part 1] {len(chk_cols)} neutral signal/KS/pillar cols max_abs_diff == {sig_max_diff}", flush=True)

    bundle = _load_bundle()
    store24 = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date="2024-12-31")
    mdf24, _, valves24 = wc.load_macro_and_benchmark(store24.dates_ev, cutoff_date="2024-12-31")
    cx24 = np.where(mdf24["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 1.0, 0.0)
    w_cx24 = np.minimum(cx24, valves24["std"])

    l24, _, n24 = _run_bundle_sim(bundle, store24, sig_24, w_cx24, max_t=None)

    # Compare strictly on entry_date < '2024-12-31' (2024-12-31 bar is T-1 EOD_OPEN close on truncated ledger)
    tr_full = pd.read_csv(SEAL_DIR / "s3_v4_final_trades_10y.csv")
    # Canonicalize l24 through identical CSV float64 serialization as s3_v4_final_trades_10y.csv
    l24_csv = pd.read_csv(io.StringIO(l24.to_csv(index=False)))
    sort_cols = [c for c in ("entry_date", "ticker", "rail", "leg_type", "alloc_frac") if c in tr_full.columns]
    f_sub = tr_full[tr_full["entry_date"] < "2024-12-31"].sort_values(sort_cols).reset_index(drop=True)
    t_sub_raw = l24[l24["entry_date"] < "2024-12-31"].sort_values(sort_cols).reset_index(drop=True)
    t_sub = l24_csv[l24_csv["entry_date"] < "2024-12-31"].sort_values(sort_cols).reset_index(drop=True)

    assert len(f_sub) == len(t_sub), f"Trade count mismatch pre-2024-12-31: full={len(f_sub)} vs trunc={len(t_sub)}"
    mis = int(
        (f_sub["signal_date"].astype(str) != t_sub["signal_date"].astype(str)).sum()
        + (f_sub["entry_date"].astype(str) != t_sub["entry_date"].astype(str)).sum()
        + (f_sub["ticker"].astype(str) != t_sub["ticker"].astype(str)).sum()
    )
    sc_diff = float(np.max(np.abs(f_sub["score"].to_numpy(np.float64) - t_sub["score"].to_numpy(np.float64))))
    px_diff = float(np.max(np.abs(f_sub["entry_px"].to_numpy(np.float64) - t_sub["entry_px"].to_numpy(np.float64))))
    raw_px_ulp = float(np.max(np.abs(f_sub["entry_px"].to_numpy(np.float64) - t_sub_raw["entry_px"].to_numpy(np.float64))))

    # Closed legs before forced EOD_OPEN on 2024-12-31
    fc = f_sub[f_sub["exit_date"] <= "2024-12-30"].reset_index(drop=True)
    tc = t_sub[t_sub["exit_date"] <= "2024-12-30"].reset_index(drop=True)
    assert len(fc) == len(tc), f"Closed legs count mismatch: {len(fc)} vs {len(tc)}"
    mis += int((fc["exit_date"].astype(str) != tc["exit_date"].astype(str)).sum())
    ret_diff = float(np.max(np.abs(fc["ret"].to_numpy(np.float64) - tc["ret"].to_numpy(np.float64)))) if len(fc) else 0.0

    # Daily NAV vs exact float64 parquet up to 2024-12-30 (before 2024-12-31 EOD_OPEN close)
    nav_full = pd.read_parquet(SEAL_DIR / "s3_v4_final_daily_nav.parquet")
    nf_sub = nav_full[nav_full["date"] <= "2024-12-30"].reset_index(drop=True)
    n24_sub = n24[n24["date"] <= "2024-12-30"].reset_index(drop=True)
    assert len(nf_sub) == len(n24_sub)
    nav_diff = float(np.max(np.abs(nf_sub["nav"].to_numpy(np.float64) - n24_sub["nav"].to_numpy(np.float64))))
    raw_dret_ulp = float(np.max(np.abs(nf_sub["ret"].to_numpy(np.float64) - n24_sub["ret"].to_numpy(np.float64))))
    assert raw_px_ulp < 1e-11 and raw_dret_ulp < 1e-12, f"Float64 ULP bound exceeded: px={raw_px_ulp} ret={raw_dret_ulp}"

    max_abs_diff = max(sig_max_diff, sc_diff, px_diff, ret_diff, nav_diff)
    assert max_abs_diff == 0.0 and mis == 0, f"TRUNC FAILED: diff={max_abs_diff} mis={mis}"

    rss = eng.rss_mb()
    if tmp_parq.exists():
        tmp_parq.unlink()

    proof = {
        "cutoff_date": "2024-12-31",
        "trunc_dates": int(store24.n_dates),
        "sig_max_abs_diff": sig_max_diff,
        "trades_pre_20241231_checked": int(len(t_sub)),
        "closed_legs_checked": int(len(tc)),
        "score_max_abs_diff": sc_diff,
        "entry_px_csv_canonical_max_abs_diff": px_diff,
        "closed_ret_csv_canonical_max_abs_diff": ret_diff,
        "nav_parquet_pre_1230_max_abs_diff": nav_diff,
        "raw_csv_entry_px_ulp_diff": raw_px_ulp,
        "raw_parquet_daily_ret_ulp_diff": raw_dret_ulp,
        "trunc_max_abs_diff": max_abs_diff,
        "max_abs_nav_diff": nav_diff,
        "max_abs_diff": max_abs_diff,
        "trade_mismatches": mis,
        "status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss,
    }
    (SEAL_DIR / "trunc_20241231_proof_s3_final.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(
        f"[Trunc Proof PASS] trades={len(t_sub)} closed={len(tc)} nav_diff={nav_diff} max_abs_diff={max_abs_diff} "
        f"(raw_ulp_px={raw_px_ulp:.2e}, raw_ulp_dret={raw_dret_ulp:.2e}) mismatches={mis} RSS={rss} MB",
        flush=True,
    )


def _scale_weights_mu(base_wts: dict[str, float], mu: float) -> dict[str, float]:
    """Scale non-L0 neutral Steel weights by `mu`, adjusting `p_l0_bull` complement cleanly."""
    out = dict(base_wts)
    non_l0_sum = sum(v for k, v in base_wts.items() if k != "p_l0_bull")
    if non_l0_sum <= 0 or "p_l0_bull" not in out:
        return out
    new_non = min(0.75, max(0.05, non_l0_sum * float(mu)))
    scale = new_non / non_l0_sum
    for k in list(out.keys()):
        if k != "p_l0_bull":
            out[k] = round(out[k] * scale, 5)
    out["p_l0_bull"] = round(max(0.10, 1.0 - new_non), 5)
    return out


def phase_wf_plateau() -> None:
    t0 = time.time()
    bundle = _load_bundle()
    sig_df = pd.read_parquet(SEAL_DIR / "_cache_s3_v4_signals.parquet")
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)
    dates = store.dates_ev.astype(str)

    cx = np.where(mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 1.0, 0.0)
    w_std = np.minimum(cx, valves["std"])
    w_tight = np.minimum(cx, valves["tight"])
    w_loose = np.minimum(cx, valves["loose"])

    ra_anc = bundle["rail_a_spec"]
    rb_anc = bundle["rail_b_spec"]
    w_a_anc = float(bundle["w_rail_a"])
    ha_anc = int(ra_anc.get("max_hold_days", 180))
    hb_anc = int(rb_anc.get("max_hold_days", 150))

    # -------------------------------------------------------------------------
    # 1. Real 16-Point +/-20% Parameter Plateau around S3_V4_FINAL_SEALED
    # -------------------------------------------------------------------------
    plat_cases = [
        ("w_rail_a_m20",        w_std, None, None, round(w_a_anc * 0.80, 3), None, None, None),
        ("w_rail_a_p20",        w_std, None, None, min(0.90, round(w_a_anc * 1.20, 3)), None, None, None),
        ("rail_a_H_m20_144",    w_std, None, None, w_a_anc, {"max_hold_days": int(round(ha_anc * 0.80))}, None, None),
        ("rail_a_H_p20_216",    w_std, None, None, w_a_anc, {"max_hold_days": int(round(ha_anc * 1.20))}, None, None),
        ("rail_b_H_m20_120",    w_std, None, None, w_a_anc, None, {"max_hold_days": int(round(hb_anc * 0.80))}, None),
        ("rail_b_H_p20_180",    w_std, None, None, w_a_anc, None, {"max_hold_days": int(round(hb_anc * 1.20))}, None),
        ("early_stop_m20_9.6",  w_std, None, None, w_a_anc, {"early_stop_pct": 0.096}, {"early_stop_pct": 0.096}, None),
        ("early_stop_p20_14.4", w_std, None, None, w_a_anc, {"early_stop_pct": 0.144}, {"early_stop_pct": 0.144}, None),
        ("trim_thresh_m20_32",  w_std, None, None, w_a_anc, {"trim_gain_thresh": 0.32}, {"trim_gain_thresh": 0.32}, None),
        ("trim_thresh_p20_48",  w_std, None, None, w_a_anc, {"trim_gain_thresh": 0.48}, {"trim_gain_thresh": 0.48}, None),
        ("sweet_cap_m20",       w_std, None, None, w_a_anc, None, None, {"sweet_lo": -0.016, "sweet_hi_10cm": 0.016, "sweet_hi_20cm": 0.032}),
        ("sweet_cap_p20",       w_std, None, None, w_a_anc, None, None, {"sweet_lo": -0.024, "sweet_hi_10cm": 0.024, "sweet_hi_20cm": 0.048}),
        ("w10a_valve_tight",    w_tight, None, None, w_a_anc, None, None, None),
        ("w10a_valve_loose",    w_loose, None, None, w_a_anc, None, None, None),
        ("steel_wts_m20",       w_std, {**ra_anc, "weights": _scale_weights_mu(ra_anc["weights"], 0.80)}, {**rb_anc, "weights": _scale_weights_mu(rb_anc["weights"], 0.80)}, w_a_anc, None, None, None),
        ("steel_wts_p20",       w_std, {**ra_anc, "weights": _scale_weights_mu(ra_anc["weights"], 1.20)}, {**rb_anc, "weights": _scale_weights_mu(rb_anc["weights"], 1.20)}, w_a_anc, None, None, None),
    ]

    plat_rows = []
    for pname, wv, ra_o, rb_o, wa_o, e6a, e6b, eno in plat_cases:
        l_p, d_p, n_p = _run_bundle_sim(
            bundle, store, sig_df, wv,
            ra_override=ra_o, rb_override=rb_o, w_a_override=wa_o,
            e6_ov_a=e6a, e6_ov_b=e6b, entry_ov=eno,
        )
        rr = n_p["ret"].to_numpy(np.float64)
        exp = n_p["exposure"].to_numpy(np.float64)
        w10 = wc._window_stats(dates, rr, csi_ret, exp, "2016-01-01", "2026-12-31")
        wo = wc._window_stats(dates, rr, csi_ret, exp, "2024-01-01", "2026-12-31")
        wr = round(float((l_p["ret"] > 0).mean() * 100.0), 1)
        ok = bool(w10["ret_pct"] >= 1500.0 and w10["calmar"] >= 1.15 and wo["excess_ret_pct"] >= 50.0 and wr >= 45.0)
        plat_rows.append({
            "param_name": pname,
            "ret_pct": w10["ret_pct"],
            "cagr_pct": w10["cagr_pct"],
            "wr_pct": wr,
            "mdd_pct": w10["mdd_pct"],
            "calmar": w10["calmar"],
            "oos2426_ex": wo["excess_ret_pct"],
            "pass": ok,
        })
        del l_p, d_p, n_p
        gc.collect()

    df_plat = pd.DataFrame(plat_rows)
    df_plat.to_csv(SEAL_DIR / "_s3_v4_plateau_grid.csv", index=False)
    print(f"[Plateau Done] pass={int(df_plat['pass'].sum())}/{len(df_plat)} min_ret={df_plat['ret_pct'].min():.1f}% med_ret={df_plat['ret_pct'].median():.1f}% min_calmar={df_plat['calmar'].min():.2f}", flush=True)

    # -------------------------------------------------------------------------
    # 2. Explicit Wave 10A Cooling-Valve Ablation (with_valve vs no_valve)
    # -------------------------------------------------------------------------
    _, _, nav_with = _run_bundle_sim(bundle, store, sig_df, w_std)
    _, _, nav_no = _run_bundle_sim(bundle, store, sig_df, cx)
    valve_abl = {
        "with_valve": nav_with[["date", "ret", "nav"]].to_dict("records"),
        "no_valve": nav_no[["date", "ret", "nav"]].to_dict("records"),
    }
    (SEAL_DIR / "_s3_v4_valve_ablation.json").write_text(json.dumps(valve_abl), encoding="utf-8")
    del nav_with, nav_no, valve_abl
    gc.collect()

    # -------------------------------------------------------------------------
    # 3. Strictly Causal 2019->2026 Annual Rolling Walk-Forward (`mu in [0.80..1.20]`)
    # -------------------------------------------------------------------------
    mu_grid = [0.80, 0.90, 1.00, 1.10, 1.20]
    wf_years = list(range(2019, 2027))
    wf_cache = {"years": wf_years, "mu_grid": mu_grid, "fit_records": {}, "eval_records": {}}

    for yr in wf_years:
        train_cut_d = f"{yr - 1}-12-31"
        t_tr_end = int(np.searchsorted(dates, train_cut_d, side="right"))
        sig_tr = sig_df[sig_df["date"] <= train_cut_d]
        best_mu, best_obj = 1.00, -1e9
        best_info = {}
        for mu in mu_grid:
            ra_m = {**ra_anc, "weights": _scale_weights_mu(ra_anc["weights"], mu)}
            rb_m = {**rb_anc, "weights": _scale_weights_mu(rb_anc["weights"], mu)}
            lt, _, nt = _run_bundle_sim(bundle, store, sig_tr, w_std, max_t=t_tr_end, ra_override=ra_m, rb_override=rb_m)
            pr = nt["ret"].to_numpy(np.float64)
            nav_t = nt["nav"].to_numpy(np.float64)
            pk_t = np.maximum.accumulate(np.r_[1.0, nav_t])
            mdd_t = float(np.min(np.r_[1.0, nav_t] / np.maximum(pk_t, 1e-12) - 1.0)) * 100.0
            yrs_t = max(len(pr) / 243.0, 0.5)
            cagr_t = (float(nav_t[-1]) ** (1.0 / yrs_t) - 1.0) * 100.0
            cal_t = round(cagr_t / abs(mdd_t), 3) if abs(mdd_t) > 0.5 else 0.0
            sh_t = round(float(np.mean(pr)) / max(float(np.std(pr)), 1e-9) * np.sqrt(243.0), 3)
            obj = (cal_t + 0.4 * sh_t) if len(lt) >= 35 else -99.0
            if obj > best_obj:
                best_obj, best_mu = obj, mu
                best_info = {"mu_star": mu, "train_calmar": cal_t, "train_sharpe": sh_t, "train_n_legs": int(len(lt))}
            del lt, nt
        del sig_tr
        wf_cache["fit_records"][str(yr - 1)] = best_info

        # Blindly evaluate year `yr` strictly up to `yr-12-31` using locked `best_mu`
        y_cut_d = f"{yr}-12-31"
        t_y0 = int(np.searchsorted(dates, f"{yr}-01-01", side="left"))
        t_y1 = int(np.searchsorted(dates, y_cut_d, side="right"))
        sig_y = sig_df[sig_df["date"] <= y_cut_d]
        ra_l = {**ra_anc, "weights": _scale_weights_mu(ra_anc["weights"], best_mu)}
        rb_l = {**rb_anc, "weights": _scale_weights_mu(rb_anc["weights"], best_mu)}
        ly, _, ny = _run_bundle_sim(bundle, store, sig_y, w_std, max_t=t_y1, ra_override=ra_l, rb_override=rb_l)
        del sig_y
        pr_yr = ny["ret"].to_numpy(np.float64)[t_y0:t_y1]
        cr_yr = csi_ret[t_y0:t_y1]
        if not ly.empty:
            ly_sub = ly[(ly["entry_date"] >= f"{yr}-01-01") & (ly["entry_date"] <= y_cut_d)]
        else:
            ly_sub = ly
        n_y = int(len(ly_sub))
        wr_y = round(float((ly_sub["ret"] > 0).mean() * 100.0), 1) if n_y > 0 else None
        wf_cache["eval_records"][str(yr)] = {
            "daily_ret": [round(float(x), 8) for x in pr_yr],
            "csi300_ret": [round(float(x), 8) for x in cr_yr],
            "n_trades": n_y,
            "wr_pct": wr_y,
        }
        del ly, ny
        gc.collect()
        print(
            f"  [WF {yr}] train<= {yr-1}-12-31 mu_star={best_mu} | blind n={n_y} wr={wr_y}% yr_ret={(np.prod(1+pr_yr)-1)*100:+.1f}% vs CSI={(np.prod(1+cr_yr)-1)*100:+.1f}%",
            flush=True,
        )

    wf_cache["peak_rss_mb"] = eng.rss_mb()
    wf_cache["elapsed_sec"] = round(time.time() - t0, 2)
    (SEAL_DIR / "_s3_v4_wf_cache.json").write_text(json.dumps(wf_cache, ensure_ascii=False), encoding="utf-8")
    print(f"[WF+Plateau Done] elapsed={wf_cache['elapsed_sec']}s RSS={wf_cache['peak_rss_mb']} MB", flush=True)


def phase_audit() -> None:
    t0 = time.time()
    import v4_universal_double_audit as uda

    # 1. Red-Team Gatekeeper 1 (9 Hard Gates G1..G9)
    subprocess.run([
        "nice", "-n", "10", sys.executable,
        str(W1_DIR / "s3_final_redteam_gatekeeper.py"),
        "--trades-csv", str(SEAL_DIR / "s3_v4_final_trades_10y.csv"),
        "--nav-csv", str(SEAL_DIR / "_s3_v4_final_daily_nav.csv"),
        "--out-dir", str(SEAL_DIR),
        "--config-id", "S3_V4_FINAL_SEALED",
        "--trunc-proof", str(SEAL_DIR / "trunc_20241231_proof_s3_final.json"),
        "--base-bps", "30",
    ], env=_sub_env(), check=True)
    gk_res = json.loads((SEAL_DIR / "S3_V4_FINAL_SEALED_redteam_gatekeeper.json").read_text(encoding="utf-8"))

    # 2. Universal Double-Layer Audit 2 (ALL 6 Mandatory Modules incl. Real 2019->2026 WF + +/-20% Plateau + Explicit Valve + Trunc)
    wf_cache = json.loads((SEAL_DIR / "_s3_v4_wf_cache.json").read_text(encoding="utf-8"))

    def _wf_fit(train_end_year: int, ctx: dict) -> dict:
        rec = wf_cache["fit_records"][str(train_end_year)]
        assert str(train_end_year) in wf_cache["fit_records"]
        return dict(rec)

    def _wf_eval(yr: int, params: dict, ctx: dict) -> dict:
        rec = wf_cache["eval_records"][str(yr)]
        assert abs(params["mu_star"] - wf_cache["fit_records"][str(yr - 1)]["mu_star"]) < 1e-9
        return dict(rec)

    uda_sealed = uda.run_double_audit(
        trades_df=SEAL_DIR / "s3_v4_final_trades_10y.csv",
        config_id="S3_V4_FINAL_SEALED",
        daily_nav_df=SEAL_DIR / "_s3_v4_final_daily_nav.csv",
        param_grid_df=SEAL_DIR / "_s3_v4_plateau_grid.csv",
        valve_ablation_navs=SEAL_DIR / "_s3_v4_valve_ablation.json",
        wf_spec={"years": wf_cache["years"], "fit_fn": _wf_fit, "eval_fn": _wf_eval},
        trunc_proof_json=SEAL_DIR / "trunc_20241231_proof_s3_final.json",
        base_bps=30,
        strategy_scope="s3",
        run_kill_switch_check=True,
        out_json=SEAL_DIR / "_s3_v4_universal_audit_sealed.json",
        out_md=SEAL_DIR / "_s3_v4_universal_audit_report.md",
    )

    gk_g1_g8 = all(gk_res["gates"][g]["passed"] for g in gk_res["gates"] if not g.startswith("G9"))
    g9 = gk_res["gates"].get("G9_V4_UNIVERSAL_DOUBLE_AUDIT", {})
    gk_g9_clean = bool(g9.get("infra_clean")) and (g9.get("truncation_status") == "PASS") and (len(g9.get("block_reasons", [])) == 0)
    gk_effective_ok = bool(gk_g1_g8 and gk_g9_clean)
    overall = "BLOCK" if ((not gk_effective_ok) or uda_sealed["overall_verdict"] == "BLOCK") else (
        "WARN" if uda_sealed["overall_verdict"] == "WARN" else "PASS"
    )
    combined = {
        "schema_version": "s3_v4_double_audit_verdict_v1",
        "config_id": "S3_V4_FINAL_SEALED",
        "overall_verdict": overall,
        "gatekeeper_layer1_passed": f"{gk_res.get('n_gates_passed')}/{gk_res.get('n_gates_total')}",
        "gatekeeper_layer1_effective_pass": gk_effective_ok,
        "gatekeeper_g1_g8_all_pass": gk_g1_g8,
        "gatekeeper_g9_infra_and_trunc_clean": gk_g9_clean,
        "gatekeeper_layer1": gk_res,
        "universal_double_audit_layer2": uda_sealed,
        "truncation_proof": json.loads((SEAL_DIR / "trunc_20241231_proof_s3_final.json").read_text(encoding="utf-8")),
        "audit_peak_rss_mb": max(eng.rss_mb(), float(gk_res.get("peak_rss_mb", 0.0)), float(wf_cache.get("peak_rss_mb", 0.0))),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (SEAL_DIR / "s3_v4_double_audit_verdict.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"[S3 V4 DOUBLE AUDIT COMPLETE] OVERALL={overall} | GK1={combined['gatekeeper_layer1_passed']} (G1-G8={gk_g1_g8}, G9_infra_trunc={gk_g9_clean}) | UDA2={uda_sealed['overall_verdict']}")
    for mk, mv in uda_sealed["modules"].items():
        print(f"  Module {mk:24s} -> {mv.get('status')}")
    print(f"  Blocks: {uda_sealed['block_reasons']} | Warns: {uda_sealed['warn_reasons']}")
    print(f"  Peak RSS across all isolated phases: {combined['audit_peak_rss_mb']} MB")
    print("=" * 78, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "trunc_sig", "trunc", "wf_plateau", "audit"])
    args = ap.parse_args()

    if args.phase == "trunc_sig":
        phase_trunc_sig()
    elif args.phase == "trunc":
        phase_trunc()
    elif args.phase == "wf_plateau":
        phase_wf_plateau()
    elif args.phase == "audit":
        phase_audit()
    else:
        for ph in ("trunc", "wf_plateau", "audit"):
            subprocess.run([sys.executable, __file__, "--phase", ph], env=_sub_env(), check=True)


if __name__ == "__main__":
    main()
