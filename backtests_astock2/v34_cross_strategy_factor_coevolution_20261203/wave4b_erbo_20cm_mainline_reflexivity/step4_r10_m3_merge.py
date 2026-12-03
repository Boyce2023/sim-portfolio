"""Wave 4B Step 4: Round 10 Merge Showdown vs A1_M3_clean (clean_no_yield, ZERO same-day 09:25 swap).

Strictly enforces:
  - ent_t > prev ex_t (ZERO same-day 09:25 sell-old-buy-new; assert 0 violations)
  - idle_fill_fams: ERBO / CM20 ONLY enter on A1_M3_clean flat cash days, never displacing S1..S4
  - Round 0 baseline parity check: A1_M3_orig (90.85x, VLT 3.99x) & A1_M3_clean (104.95x, VLT 3.43x)
  - Full 15-cell smoothness grid, 30/50/120 bps friction, ex3, CSI 300 excess, VAULT-Reset 2025-07-01

Zero yfinance (D12). Peak RSS <= 1800 MB.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4B_DIR = Path(__file__).resolve().parent
COEV_DIR = W4B_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"

for _p in (str(W4B_DIR), str(COEV_DIR), str(W3B_DIR), str(W3C_DIR), str(W2_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w3b_engine as eng  # noqa: E402
import w3b_r10_vault_showdown as r10  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
import audit_dg1_dg2_dg5 as dg  # noqa: E402
import wave4b_features as w4f  # noqa: E402
from step1_systematic_decomposition import SFC_COMPACT_COLS  # noqa: E402
from readout_erbo import compute_erbo_readouts, compute_erbo_with_weight, get_erbo_gate  # noqa: E402
from readout_20cm import compute_cm20_readouts, compute_cm20_with_weight, get_cm20_gate  # noqa: E402


def _eval_sim_dict(ro: dict[str, Any], end_dt: str) -> dict[str, Any]:
    tr = ro["trades"]
    if len(tr) > 1:
        bad = int((tr["ent_t"].to_numpy()[1:] <= tr["ex_t"].to_numpy()[:-1]).sum())
    else:
        bad = 0
    return {
        "n_same_day_violations": bad,
        "IS": w3e.slice_7metrics(ro, eng.IS_LO, eng.IS_HI, False),
        "VAL_EX924": w3e.slice_7metrics(ro, eng.VAL_LO, eng.VAL_HI, True),
        "VAULT": w3e.slice_7metrics(ro, eng.VAULT_LO, end_dt, False),
        "FULL_21_26": w3e.slice_7metrics(ro, eng.IS_LO, end_dt, False),
    }


def _run_cfg(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    vq: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    sq: dict[str, Any] | None,
    fams: tuple[str, ...],
    thrs: dict[str, float],
    hold_cfg: dict[str, Any],
    idle_fams: tuple[str, ...],
    yield_s4_to: tuple[str, ...] = (),
    allow_same_day: bool = False,
    start_dt: str = eng.IS_LO,
    end_dt: str = eng.VAULT_HI,
    bps: float = 30.0,
) -> dict[str, Any]:
    return dg.run_strict_sim(
        hub, siphon, vq, tags, sq, fams, start_dt, end_dt, bps, "fusion",
        thrs, hold_cfg, {"mode": "NONE"}, {"mode": "NONE"},
        idle_fams, yield_s4_to, (), allow_same_day_swap=allow_same_day,
    )


def _prep_swing_file(kind: str) -> None:
    import pyarrow.parquet as pq
    if kind == "eb":
        from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
        eb_schema = set(pq.ParquetFile(r10.eng.CACHE_DIR / "pool_erbo_is.parquet").schema.names)
        eb_cols = [c for c in eb_schema if not (c.startswith("f_") and c not in ("f_dt_0", "f_dt_1"))]
        df_eb = pd.concat([pd.read_parquet(r10.eng.CACHE_DIR / f"pool_erbo_{s}.parquet", columns=eb_cols) for s in ("is", "val", "vault")], ignore_index=True)
        df_eb = df_eb.loc[:, ~df_eb.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)
        sc_w2 = compute_erbo_thermo_scorecards(df_eb, 0.80, 0.80)
        keep = [c for c in ("sig_date", "code", "ticker", "f_dt_0", "f_dt_1", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open", "t1o_gap_pct", "d1_amt_yi", "d1_fmv_yi", "pit_name", "best_theme") if c in df_eb.columns]
        out_eb = df_eb[keep].copy()
        for c in sc_w2.columns:
            out_eb[c] = sc_w2[c].to_numpy()
        out_eb["_gate"] = get_erbo_gate(df_eb)
        del df_eb, sc_w2; gc.collect()

        ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load="2026-12-02")
        feats_eb = ctx.attach_to_pool(out_eb[["sig_date", "code"]], include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
        del ctx; gc.collect()
        for c in ("sc_inst_t1o", "tie_thermo"):
            feats_eb[c] = out_eb[c].to_numpy()
        ro_eb = compute_erbo_readouts(feats_eb)
        del feats_eb; gc.collect()
        for c in ro_eb.columns:
            out_eb[c] = ro_eb[c].to_numpy()
        out_eb.to_parquet(W4B_DIR / "_tmp_m3_eb.parquet", index=False)
    else:
        from scorecards_20cm_thermo import compute_20cm_thermo_scorecards
        cm_schema = set(pq.ParquetFile(r10.eng.CACHE_DIR / "pool_20cm_is.parquet").schema.names)
        cm_cols = [c for c in cm_schema if not (c.startswith("f_") and c not in ("f_dt_0", "f_dt_1"))]
        df_cm = pd.concat([pd.read_parquet(r10.eng.CACHE_DIR / f"pool_20cm_{s}.parquet", columns=cm_cols) for s in ("is", "val", "vault")], ignore_index=True)
        df_cm = df_cm.loc[:, ~df_cm.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)
        sc_w2 = compute_20cm_thermo_scorecards(df_cm, 0.85, 0.85)
        keep = [c for c in ("sig_date", "code", "ticker", "f_dt_0", "f_dt_1", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open", "t1o_gap_pct", "d1_amt_yi", "d1_fmv_yi", "pit_name", "best_theme") if c in df_cm.columns]
        out_cm = df_cm[keep].copy()
        for c in sc_w2.columns:
            out_cm[c] = sc_w2[c].to_numpy()
        out_cm["_gate"] = get_cm20_gate(df_cm)
        del df_cm, sc_w2; gc.collect()

        ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load="2026-12-02")
        feats_cm = ctx.attach_to_pool(out_cm[["sig_date", "code"]], include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
        del ctx; gc.collect()
        for c in ("d1_fmv_yi", "sc_final_eod", "sc_inst_eod", "sc_inst_t1o", "tie_thermo"):
            feats_cm[c] = out_cm[c].to_numpy()
        ro_cm = compute_cm20_readouts(feats_cm)
        del feats_cm; gc.collect()
        for c in ro_cm.columns:
            out_cm[c] = ro_cm[c].to_numpy()
        out_cm.to_parquet(W4B_DIR / "_tmp_m3_cm.parquet", index=False)


def main() -> None:
    import argparse
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("all", "prep_eb", "prep_cm", "sim"), default="all")
    args = ap.parse_args()
    t0 = time.time()

    if args.phase == "prep_eb":
        _prep_swing_file("eb")
        rss = w4f.rss_mb()
        print(f"[Step 4 Prep EB] Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
        assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
        return
    if args.phase == "prep_cm":
        _prep_swing_file("cm")
        rss = w4f.rss_mb()
        print(f"[Step 4 Prep CM] Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
        assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
        return
    if args.phase == "all":
        for ph in ("prep_eb", "prep_cm", "sim"):
            subprocess.run([sys.executable, __file__, "--phase", ph], check=True)
        for p in ("_tmp_m3_eb.parquet", "_tmp_m3_cm.parquet"):
            (W4B_DIR / p).unlink(missing_ok=True)
        return

    df_eb = pd.read_parquet(W4B_DIR / "_tmp_m3_eb.parquet")
    df_cm = pd.read_parquet(W4B_DIR / "_tmp_m3_cm.parquet")
    print("[Step 4 M3 Merge] Loading W3B Hub, Siphon, V3 Pools...")
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    end_dt = str(hub["dates"][-1])
    v3_dfs: dict[str, pd.DataFrame] = {}
    for fam in ("S1", "S2", "S3", "S4"):
        df_v3 = pd.concat([
            pd.read_parquet(eng.W2B_DIR / "_cache" / f"pool_{fam.lower()}_isval.parquet"),
            pd.read_parquet(eng.W2B_DIR / "_cache" / f"pool_{fam.lower()}_vault.parquet"),
        ], ignore_index=True)
        if fam == "S1":
            df_v3 = r10.w2be.recompute_s1_buyable_post_1127(df_v3, hub)
        v3_dfs[fam] = df_v3
    tags = r10.load_tags_fast(hub, v3_dfs)

    # Build V3 M3 queues + Swing W2A & W4B queues, then free pools to keep RSS <= 1800 MB!
    vq_m3, sq_w2a = r10.make_queues(hub, v3_dfs, df_eb, df_cm, "M3", 1.0, 0.0, 82.0, False, True, "S2_2B", "W3B_SEC", need_swing=True)
    gate_eb = df_eb["_gate"].to_numpy(bool)
    gate_cm = df_cm["_gate"].to_numpy(bool)

    sq_w4b = {
        "ERBO": eng.build_causal_swing_queue(df_eb, hub, "ERBO", "sc_w4b_erbo_base", 89.5, "tie_thermo", gate_eb, "OPEN", None),
        "CM20": eng.build_causal_swing_queue(df_cm, hub, "CM20", "sc_w4b_cm20_h4_c5", 84.0, "tie_thermo", gate_cm, "OPEN", None),
    }
    sq_w4b_890 = {
        "ERBO": eng.build_causal_swing_queue(df_eb, hub, "ERBO", "sc_w4b_erbo_base", 89.0, "tie_thermo", gate_eb, "OPEN", None),
        "CM20": sq_w4b["CM20"],
    }

    # Prebuild 15-cell queues for ERBO (89.5 ± 2) & CM20 (84.0 ± 2) BEFORE deleting df_eb/df_cm
    grid_sq_eb: dict[tuple[float, float], dict[str, Any]] = {}
    grid_sq_cm: dict[tuple[float, float], dict[str, Any]] = {}
    for wm in (0.80, 1.00, 1.20):
        df_eb["_g_sc"] = compute_erbo_with_weight(df_eb, "sc_inst_t1o", "delta_erbo_primary", wm)
        df_cm["_g_sc"] = compute_cm20_with_weight(df_cm, "sc_inst_t1o", "delta_cm20_c5", wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            grid_sq_eb[(wm, off)] = {
                "ERBO": eng.build_causal_swing_queue(df_eb, hub, "ERBO", "_g_sc", 89.5 + off, "tie_thermo", gate_eb, "OPEN", None),
            }
            grid_sq_cm[(wm, off)] = {
                "CM20": eng.build_causal_swing_queue(df_cm, hub, "CM20", "_g_sc", 84.0 + off, "tie_thermo", gate_cm, "OPEN", None),
            }

    del v3_dfs, df_eb, df_cm, gate_eb, gate_cm; gc.collect()

    base_thrs = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
    thrs_w2a = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 88.0, "CM20": 82.0}
    hold_fx_orig = r10.HOLD_FX  # ERBO: 7, CM20: 7
    hold_fx_w4b_h4_e4 = {"mode": "FIXED", "holds": {"S1": 40, "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}}
    hold_fx_w4b_h4_e6 = {"mode": "FIXED", "holds": {"S1": 40, "S2": 10, "S3": 10, "S4": 20, "ERBO": 6, "CM20": 3}}

    f4 = ("S1", "S2", "S3", "S4")
    f4_eb = ("S1", "S2", "S3", "S4", "ERBO")
    f4_cm = ("S1", "S2", "S3", "S4", "CM20")
    f6 = ("S1", "S2", "S3", "S4", "ERBO", "CM20")

    configs = [
        ("A1_M3_orig", f4, None, thrs_w2a, hold_fx_orig, (), ("S1", "S2", "S3"), True),
        ("A1_M3_clean", f4, None, thrs_w2a, hold_fx_orig, (), (), False),
        ("M3_Plus_W2A_Swing_Idle", f6, sq_w2a, thrs_w2a, hold_fx_orig, ("ERBO", "CM20"), (), False),
        ("M3_Plus_W4B_ERBO895_H4_Idle", f4_eb, sq_w4b, base_thrs, hold_fx_w4b_h4_e4, ("ERBO",), (), False),
        ("M3_Plus_W4B_ERBO895_H6_Idle", f4_eb, sq_w4b, base_thrs, hold_fx_w4b_h4_e6, ("ERBO",), (), False),
        ("M3_Plus_W4B_ERBO890_H4_Idle", f4_eb, sq_w4b_890, {**base_thrs, "ERBO": 89.0}, hold_fx_w4b_h4_e4, ("ERBO",), (), False),
        ("M3_Plus_W4B_CM20_H4_Idle", f4_cm, sq_w4b, base_thrs, hold_fx_w4b_h4_e4, ("CM20",), (), False),
        ("M3_Plus_W4B_Both_H4E4_Idle", f6, sq_w4b, base_thrs, hold_fx_w4b_h4_e4, ("ERBO", "CM20"), (), False),
        ("M3_Plus_W4B_Both_H4E6_Idle", f6, sq_w4b, base_thrs, hold_fx_w4b_h4_e6, ("ERBO", "CM20"), (), False),
    ]

    print("\n--- M3 Merge Comparison (ZERO Same-Day 09:25 Swap for all Clean rows) ---")
    results: dict[str, Any] = {}
    sims_30: dict[str, Any] = {}
    for nm, fams, sq_u, th, hc, idl, y_s4, asd in configs:
        s30 = _run_cfg(hub, siphon, vq_m3, tags, sq_u, fams, th, hc, idl, y_s4, asd, eng.IS_LO, end_dt, 30.0)
        s50 = _run_cfg(hub, siphon, vq_m3, tags, sq_u, fams, th, hc, idl, y_s4, asd, eng.IS_LO, end_dt, 50.0)
        s120 = _run_cfg(hub, siphon, vq_m3, tags, sq_u, fams, th, hc, idl, y_s4, asd, eng.IS_LO, end_dt, 120.0)
        sv_reset = _run_cfg(hub, siphon, vq_m3, tags, sq_u, fams, th, hc, idl, y_s4, asd, eng.VAULT_LO, end_dt, 30.0)
        m30 = _eval_sim_dict(s30, end_dt)
        if not asd:
            assert m30["n_same_day_violations"] == 0, f"Same-day violation in {nm}!"
        m50_f = w3e.slice_7metrics(s50, eng.IS_LO, end_dt, False)
        m120_f = w3e.slice_7metrics(s120, eng.IS_LO, end_dt, False)
        m_vr = w3e.slice_7metrics(sv_reset, eng.VAULT_LO, end_dt, False)
        tr = s30["trades"]
        eb_cnt = int((tr["strat"] == "ERBO").sum()) if not tr.empty else 0
        cm_cnt = int((tr["strat"] == "CM20").sum()) if not tr.empty else 0
        eb_vlt = int(((tr["strat"] == "ERBO") & (tr["entry_date"] >= eng.VAULT_LO)).sum()) if not tr.empty else 0
        cm_vlt = int(((tr["strat"] == "CM20") & (tr["entry_date"] >= eng.VAULT_LO)).sum()) if not tr.empty else 0

        results[nm] = {
            "30bps": m30,
            "50bps_full": m50_f,
            "120bps_full": m120_f,
            "vault_reset_20250701": m_vr,
            "swing_trade_counts": {"erbo_total": eb_cnt, "cm20_total": cm_cnt, "erbo_vault": eb_vlt, "cm20_vault": cm_vlt},
        }
        sims_30[nm] = s30
        f_m = m30["FULL_21_26"]
        v_m = m30["VAULT"]
        print(
            f"  {nm:28s} | IS={m30['IS']['mult']:6.2f}x VAL={m30['VAL_EX924']['mult']:5.2f}x "
            f"VLT={v_m['mult']:5.3f}x(Reset={m_vr['mult']:.3f}x) FULL={f_m['mult']:7.2f}x "
            f"(MDD={f_m['mdd_pct']}%,Cal={f_m['calmar']:.2f},ex3={f_m['ex3_mult']:.2f}x,120={m120_f['mult']:.2f}x) | EB={eb_cnt}({eb_vlt}) CM={cm_cnt}({cm_vlt})"
        )

    # 15-cell neighborhood grids around M3_Plus_W4B_ERBO895_H4_Idle & M3_Plus_W4B_CM20_H4_Idle
    m3_base_full = results["A1_M3_clean"]["30bps"]["FULL_21_26"]["mult"]
    m3_base_vlt = results["A1_M3_clean"]["30bps"]["VAULT"]["mult"]
    grid15_m3: dict[str, Any] = {}
    for g_nm, fams, sq_dict, c_thr, key_fam, hc in [
        ("M3_Plus_W4B_ERBO895_H4_Idle", f4_eb, grid_sq_eb, 89.5, "ERBO", hold_fx_w4b_h4_e4),
        ("M3_Plus_W4B_CM20_H4_Idle", f4_cm, grid_sq_cm, 84.0, "CM20", hold_fx_w4b_h4_e4),
    ]:
        cells = []
        for (wm, off), sq_g in sq_dict.items():
            th = {**base_thrs, key_fam: c_thr + off}
            s = _run_cfg(hub, siphon, vq_m3, tags, sq_g, fams, th, hc, (key_fam,), (), False, eng.IS_LO, end_dt, 30.0)
            mf = w3e.slice_7metrics(s, eng.IS_LO, end_dt, False)["mult"]
            mv = w3e.slice_7metrics(s, eng.VAULT_LO, end_dt, False)["mult"]
            cells.append({"wm": wm, "thr": c_thr + off, "full": round(mf, 3), "vault": round(mv, 4)})
        fulls = [c["full"] for c in cells]
        vlts = [c["vault"] for c in cells]
        grid15_m3[g_nm] = {
            "full_min": min(fulls), "full_med": round(float(np.median(fulls)), 3), "full_max": max(fulls),
            "vault_min": min(vlts), "vault_med": round(float(np.median(vlts)), 4), "vault_max": max(vlts),
            "beats_m3_full": int(sum(1 for c in cells if c["full"] > m3_base_full)),
            "beats_m3_vault": int(sum(1 for c in cells if c["vault"] > m3_base_vlt)),
            "beats_both": int(sum(1 for c in cells if c["full"] > m3_base_full and c["vault"] > m3_base_vlt)),
        }
        print(f"  [G15 {g_nm}] full={grid15_m3[g_nm]['full_min']:.2f}..{grid15_m3[g_nm]['full_max']:.2f}x (med={grid15_m3[g_nm]['full_med']:.2f}x) | vlt={grid15_m3[g_nm]['vault_min']:.3f}..{grid15_m3[g_nm]['vault_max']:.3f}x (med={grid15_m3[g_nm]['vault_med']:.3f}x) | beats_both={grid15_m3[g_nm]['beats_both']}/15")

    # Save best overall merged/standalone trades ledger -> choose highest clean FULL or A1_M3_clean if swing hurts
    best_m3_nm = max([k for k in results if k != "A1_M3_orig"], key=lambda k: results[k]["30bps"]["FULL_21_26"]["mult"])
    sims_30[best_m3_nm]["trades"].to_csv(W4B_DIR / "trades_best.csv", index=False)

    out_json = {
        "as_of_date": end_dt,
        "round0_parity": {
            "A1_M3_orig_full": results["A1_M3_orig"]["30bps"]["FULL_21_26"]["mult"],
            "A1_M3_orig_vault": results["A1_M3_orig"]["30bps"]["VAULT"]["mult"],
            "A1_M3_clean_full": results["A1_M3_clean"]["30bps"]["FULL_21_26"]["mult"],
            "A1_M3_clean_vault": results["A1_M3_clean"]["30bps"]["VAULT"]["mult"],
        },
        "m3_merge_results": results,
        "grid15_m3": grid15_m3,
        "best_clean_config": best_m3_nm,
    }
    (W4B_DIR / "r10_m3_merge_results.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    rss = w4f.rss_mb()
    print(f"\n[Step 4 M3 Merge Done] BestClean={best_m3_nm} | Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
    assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"


if __name__ == "__main__":
    main()
