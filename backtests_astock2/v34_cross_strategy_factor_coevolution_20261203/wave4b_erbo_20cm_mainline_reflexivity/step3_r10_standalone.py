"""Wave 4B Step 3: Round 10 SINGLE-SHOT VAULT Unboxing for Standalone Strategy 5 (ERBO) & Strategy 6 (20cm补涨).

Evaluates strictly on ONE uninterrupted continuous curve [2021-01-04 .. 2026-12-02] (`eval_d15_suite`):
  - Round 0 baseline parity check
  - Strategy 5 (缩量二波 ERBO): W2A_Inst_T1O vs W4B_ERBO_BASE (thr=89.5 & 89.0) vs PureMR vs ParentH vs OpenH7
  - Strategy 6 (20cm补涨 CM20): W2A_Pure_EOD / W2A_Inst_EOD / W2A_Inst_T1O / W2A_OpenH7 / Base_T1O_H4
    vs W4B_H4_C5 (primary, thr=84.0 & 84.5) / W4B_H4_C4 / W4B_H4_PureMR / W4B_H4_ParentH / W4B_EOD_Trio
  - Full 15-cell smoothness grid (±2 thr × ±20% weight) on BOTH FULL_21_26 and VAULT
  - Locked-entry paired SpiralBreak & TP15 causal exit test on CM20_W4B_H4_C5 in IS+VAL and VAULT
  - 6-bin IS & OOS (VAULT) monotonicity
  - Generates trades_erbo_best.csv, trades_20cm_best.csv, factor_atlas_200plus.csv, r10_standalone_results.json

Zero yfinance (D12). Zero 7 fwd_* future labels. Peak RSS <= 1800 MB.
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
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4B_DIR = Path(__file__).resolve().parent
COEV_DIR = W4B_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W3_CACHE = COEV_DIR / "wave3_six_strategy_grand_showdown/_cache"

for _p in (str(W4B_DIR), str(COEV_DIR), str(W2_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _coev_engine as ce  # noqa: E402
from _r10_common import audit_vault_trades, eval_d15_suite  # noqa: E402
from run_erbo_r1_to_r9 import E2_EXITS  # noqa: E402
from run_20cm_r1_to_r9 import E3_EXITS  # noqa: E402
import wave4b_features as w4f  # noqa: E402
from step1_systematic_decomposition import SFC_COMPACT_COLS, compute_causal_open_h_outcomes  # noqa: E402
from readout_erbo import compute_erbo_readouts, compute_erbo_with_weight, get_erbo_gate, ERBO_FROZEN_SPEC  # noqa: E402
from readout_20cm import compute_cm20_readouts, compute_cm20_with_weight, get_cm20_gate, CM20_FROZEN_SPEC  # noqa: E402

FORBIDDEN_FWD = {
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
}


def _clean_d15_metrics(res: dict[str, Any]) -> dict[str, Any]:
    return res["metrics"]


def _grid15_r10(
    df: pd.DataFrame,
    out_map: dict[str, pd.DataFrame],
    cal_df: pd.DataFrame,
    buy_mode: str,
    exit_key: str,
    base_col: str,
    delta_col: str,
    center_thr: float,
    tie_col: str,
    gate: np.ndarray,
    cd_stop: int,
    base_full: float,
    base_vlt: float,
    end_dt: str,
    compute_fn,
) -> dict[str, Any]:
    cells = []
    for wm in (0.80, 1.00, 1.20):
        df["_sc_g15"] = compute_fn(df, base_col, delta_col, wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            thr = center_thr + off
            sim = ce.run_single_slot_sim(
                df, out_map[f"{buy_mode}_{exit_key}"], cal_df, "_sc_g15", thr, tie_col, gate,
                "2021-01-04", end_dt, rt_bps=30, cd_stop=cd_stop, cd_all=1, exclude_924=False,
            )
            m_full = ce.compute_metrics(sim, "2021-01-04", end_dt)
            m_is = ce.compute_metrics(sim, "2021-01-04", "2023-12-31")
            m_vlt = ce.compute_metrics(sim, "2025-07-01", end_dt)
            cells.append({
                "wm": wm, "thr": thr,
                "full": round(m_full["mult"], 4), "is": round(m_is["mult"], 4), "vault": round(m_vlt["mult"], 4),
                "n": int(m_full["n"]),
            })
    fulls = [c["full"] for c in cells]
    vlts = [c["vault"] for c in cells]
    return {
        "center_thr": center_thr,
        "full_min": round(min(fulls), 4),
        "full_med": round(float(np.median(fulls)), 4),
        "full_max": round(max(fulls), 4),
        "vault_min": round(min(vlts), 4),
        "vault_med": round(float(np.median(vlts)), 4),
        "vault_max": round(max(vlts), 4),
        "beats_base_full": int(sum(1 for c in cells if c["full"] > base_full)),
        "beats_base_vault": int(sum(1 for c in cells if c["vault"] > base_vlt)),
        "beats_both": int(sum(1 for c in cells if c["full"] > base_full and c["vault"] > base_vlt)),
        "cells": cells,
    }


def _collect_factor_ics(df: pd.DataFrame, sd: np.ndarray, gate: np.ndarray, r: np.ndarray, strat_tag: str) -> list[dict[str, Any]]:
    m_is = gate & (sd <= "2023-12-31") & np.isfinite(r)
    m_val = gate & (sd >= "2024-01-01") & (sd <= "2025-06-30") & (~((sd >= "2024-09-24") & (sd <= "2024-10-10"))) & np.isfinite(r)
    m_vlt = gate & (sd >= "2025-07-01") & np.isfinite(r)
    m_oos = m_val | m_vlt

    skip = {"sig_date", "code", "ticker", "pit_name", "best_theme", "tie_thermo", "is_5d_eod_ret", "is_5d_t1o_ret",
            "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open", "_sc_g15", "_sc_tmp"}
    rows = []
    for c in df.columns:
        if c in skip or c.startswith(("f_ht_", "f_ao_", "f_ac_", "f_sello_", "f_dt_", "f_")):
            continue
        assert c not in FORBIDDEN_FWD, f"Forbidden column detected: {c}"
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(float)

        def _ic(msk):
            sub = msk & np.isfinite(v)
            if sub.sum() < 40 or np.std(v[sub]) < 1e-12:
                return np.nan
            return float(spearmanr(v[sub], r[sub]).statistic)

        ic_is = _ic(m_is)
        ic_oos = _ic(m_oos)
        ic_vlt = _ic(m_vlt)
        rows.append({
            "factor": f"{strat_tag}::{c}",
            "raw_col": c,
            "strategy_pool": strat_tag,
            "source": "Table2_MR" if c.startswith("mr_") else ("Table1_SFC" if c.startswith(("sfc_", "stk_")) else ("W4B_Readout" if "w4b" in c or "delta_" in c else "W2A_Base")),
            "ic_is": round(ic_is, 4) if np.isfinite(ic_is) else None,
            "ic_oos_val_vault": round(ic_oos, 4) if np.isfinite(ic_oos) else None,
            "ic_vault": round(ic_vlt, 4) if np.isfinite(ic_vlt) else None,
            "same_sign_is_oos": bool(np.isfinite(ic_is) and np.isfinite(ic_oos) and (ic_is * ic_oos > 0)),
        })
    return rows


def run_erbo_base_ics() -> None:
    import pyarrow.parquet as pq
    from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
    all_cols = pq.ParquetFile(W3_CACHE / "pool_erbo_is.parquet").schema.names
    light_cols = [c for c in all_cols if not c.startswith("f_")]
    df_light = pd.concat([pd.read_parquet(W3_CACHE / f"pool_erbo_{s}.parquet", columns=light_cols) for s in ("is", "val", "vault")], ignore_index=True)
    df_light = df_light.loc[:, ~df_light.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)
    sc_w2 = compute_erbo_thermo_scorecards(df_light, 0.80, 0.80)
    for c in sc_w2.columns:
        df_light[c] = sc_w2[c].to_numpy()
    del sc_w2
    sd_arr = df_light["sig_date"].astype(str).to_numpy()
    r_arr = pd.to_numeric(df_light["is_5d_t1o_ret"], errors="coerce").to_numpy(float)
    gate_tmp = get_erbo_gate(df_light)
    base_rows = _collect_factor_ics(df_light, sd_arr, gate_tmp, r_arr, "ERBO")
    pd.DataFrame(base_rows).to_csv(W4B_DIR / "_tmp_factors_erbo_base.csv", index=False)
    keep = [c for c in ("sig_date", "code", "sc_inst_t1o", "tie_thermo", "d1_amt_yi", "d1_fmv_yi", "t1o_gap_pct", "is_5d_t1o_ret") if c in df_light.columns]
    df_min = df_light[keep].copy()
    df_min["_gate"] = gate_tmp
    df_min.to_parquet(W4B_DIR / "_tmp_min_erbo.parquet", index=False)


def run_erbo_feats(end_dt: str) -> None:
    df_min = pd.read_parquet(W4B_DIR / "_tmp_min_erbo.parquet")
    sd_arr = df_min["sig_date"].astype(str).to_numpy()
    r_arr = pd.to_numeric(df_min["is_5d_t1o_ret"], errors="coerce").to_numpy(float)
    gate_tmp = df_min["_gate"].to_numpy(bool)

    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=end_dt)
    feats = ctx.attach_to_pool(df_min[["sig_date", "code"]], include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    del ctx; gc.collect()

    factor_rows = _collect_factor_ics(feats, sd_arr, gate_tmp, r_arr, "ERBO")
    for c in df_min.columns:
        if c not in ("sig_date", "code", "_gate"):
            feats[c] = df_min[c].to_numpy()
    del df_min; gc.collect()
    ro = compute_erbo_readouts(feats)
    del feats; gc.collect()
    factor_rows.extend(_collect_factor_ics(ro, sd_arr, gate_tmp, r_arr, "ERBO"))

    m_is, m_oos, m_vlt = sd_arr <= "2023-12-31", sd_arr >= "2024-01-01", sd_arr >= "2025-07-01"
    mono = {}
    for nm, sc_s in [("W2A_Inst_T1O", ro["sc_inst_t1o"]), ("ERBO_W4B_BASE", ro["sc_w4b_erbo_base"])]:
        df_m = pd.DataFrame({nm: sc_s.to_numpy(float), "ret": r_arr})
        mono[nm] = {
            "IS": ce.compute_monotonicity(df_m[m_is], nm, "ret"),
            "OOS_VAL_VAULT": ce.compute_monotonicity(df_m[m_oos], nm, "ret"),
            "VAULT_ONLY": ce.compute_monotonicity(df_m[m_vlt], nm, "ret"),
        }
    ro.to_parquet(W4B_DIR / "_tmp_ro_erbo.parquet", index=False)
    (W4B_DIR / "_tmp_mono_erbo.json").write_text(json.dumps(mono, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(factor_rows).to_csv(W4B_DIR / "_tmp_factors_erbo_new.csv", index=False)


def run_erbo_sim(cal_df: pd.DataFrame, end_dt: str) -> dict[str, Any]:
    import pyarrow.parquet as pq
    print("\n================ [R10] Strategy 5: 缩量二波 (ERBO) VAULT Unboxing ================")
    all_cols = pq.ParquetFile(W3_CACHE / "pool_erbo_is.parquet").schema.names
    need_sim_cols = [c for c in all_cols if c.startswith("f_") or c in ("sig_date", "code", "ticker", "pit_name", "best_theme", "tie_thermo", "sc_inst_t1o", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open", "t1o_gap_pct", "d1_amt_yi", "d1_fmv_yi", "is_5d_t1o_ret")]
    df = pd.concat([pd.read_parquet(W3_CACHE / f"pool_erbo_{s}.parquet", columns=need_sim_cols) for s in ("is", "val", "vault")], ignore_index=True)
    df = df.loc[:, ~df.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)
    ro = pd.read_parquet(W4B_DIR / "_tmp_ro_erbo.parquet")
    for c in ro.columns:
        df[c] = ro[c].to_numpy()
    del ro; gc.collect()

    gate = get_erbo_gate(df)
    out_map = {
        "OPEN_BASE": ce.precompute_exit_outcomes(df, "OPEN", E2_EXITS["BASE"]),
        "OPEN_OPENH7": compute_causal_open_h_outcomes(df, 7, "OPEN"),
    }

    specs = [
        ("ERBO_W2A_Inst_T1O", "OPEN", "BASE", "sc_inst_t1o", 88.0, 3),
        ("ERBO_W4B_BASE_895", "OPEN", "BASE", "sc_w4b_erbo_base", 89.5, 3),
        ("ERBO_W4B_BASE_890", "OPEN", "BASE", "sc_w4b_erbo_base", 89.0, 3),
        ("ERBO_W4B_PureMR_895", "OPEN", "BASE", "sc_w4b_erbo_puremr", 89.5, 3),
        ("ERBO_W4B_ParentH_880", "OPEN", "BASE", "sc_w4b_erbo_parent_h", 88.0, 3),
        ("ERBO_W2A_OpenH7", "OPEN", "OPENH7", "sc_inst_t1o", 88.0, 3),
        ("ERBO_W4B_OpenH7_880", "OPEN", "OPENH7", "sc_w4b_erbo_oh7", 88.0, 3),
        ("ERBO_W4B_BASE_OpenH7_895", "OPEN", "OPENH7", "sc_w4b_erbo_base", 89.5, 3),
    ]
    res_map: dict[str, Any] = {}
    for nm, bm, ek, sc_c, thr, cd in specs:
        res_map[nm] = eval_d15_suite(df, out_map, cal_df, bm, ek, sc_c, thr, "tie_thermo", gate, cd_stop=cd, end_date=end_dt)
        m30 = res_map[nm]["metrics"]["30bps"]
        m120 = res_map[nm]["metrics"]["120bps"]
        print(
            f"  {nm:24s} | IS={m30['IS']['mult']:.4f}x({m30['IS']['n']}) VAL924={m30['VAL_EX924']['mult']:.4f}x({m30['VAL_EX924']['n']}) "
            f"VAULT={m30['VAULT']['mult']:.4f}x({m30['VAULT']['n']},ex3={m30['VAULT']['ex3_mult']:.3f}x) "
            f"FULL={m30['FULL_21_26']['mult']:.4f}x(MDD={m30['FULL_21_26']['mdd_pct']}%,120={m120['FULL_21_26']['mult']:.4f}x,ex3={m30['FULL_21_26']['ex3_mult']:.4f}x)"
        )

    b30 = res_map["ERBO_W2A_Inst_T1O"]["metrics"]["30bps"]
    bo30 = res_map["ERBO_W2A_OpenH7"]["metrics"]["30bps"]
    grids = {
        "ERBO_W4B_BASE_895": _grid15_r10(df, out_map, cal_df, "OPEN", "BASE", "sc_inst_t1o", "delta_erbo_primary", 89.5, "tie_thermo", gate, 3, b30["FULL_21_26"]["mult"], b30["VAULT"]["mult"], end_dt, compute_erbo_with_weight),
        "ERBO_W4B_BASE_890": _grid15_r10(df, out_map, cal_df, "OPEN", "BASE", "sc_inst_t1o", "delta_erbo_primary", 89.0, "tie_thermo", gate, 3, b30["FULL_21_26"]["mult"], b30["VAULT"]["mult"], end_dt, compute_erbo_with_weight),
        "ERBO_W4B_OpenH7_880": _grid15_r10(df, out_map, cal_df, "OPEN", "OPENH7", "sc_inst_t1o", "delta_erbo_oh7", 88.0, "tie_thermo", gate, 3, bo30["FULL_21_26"]["mult"], bo30["VAULT"]["mult"], end_dt, compute_erbo_with_weight),
    }
    for gk, gv in grids.items():
        print(f"  [G15 {gk}] full_min={gv['full_min']:.3f}x med={gv['full_med']:.3f}x vlt_min={gv['vault_min']:.3f}x med={gv['vault_med']:.3f}x beats_both={gv['beats_both']}/15")

    # Save best ERBO trades
    best_eb_tr = res_map["ERBO_W4B_BASE_895"]["sim30"]["trades"]
    best_eb_tr.to_csv(W4B_DIR / "trades_erbo_best.csv", index=False)
    vt_audit = audit_vault_trades(best_eb_tr)
    mono = json.loads((W4B_DIR / "_tmp_mono_erbo.json").read_text(encoding="utf-8"))

    out_obj = {
        "frozen_spec": ERBO_FROZEN_SPEC,
        "tracks": {k: _clean_d15_metrics(v) for k, v in res_map.items()},
        "grid15": grids,
        "monotonicity": mono,
        "vault_audit_primary": vt_audit,
    }
    del df, out_map, res_map; gc.collect()
    return out_obj


def _paired_cm20_vault_check(df: pd.DataFrame, cal_df: pd.DataFrame, gate: np.ndarray, sc_col: str, thr: float, end_dt: str, brk_dates_codes: set[tuple[str, str]]) -> dict[str, Any]:
    """Locked-entry paired exit check (SpiralBreak + TP15) in BOTH IS+VAL and VAULT."""
    out_h4 = compute_causal_open_h_outcomes(df, 4, "OPEN")
    sim_all = ce.run_single_slot_sim(df, out_h4, cal_df, sc_col, thr, "tie_thermo", gate, "2021-01-04", end_dt, 30, 0, 1, False)
    tr_all = sim_all["trades"]
    key_map = {(str(sd), str(cd)): i for i, (sd, cd) in enumerate(zip(df["sig_date"].astype(str), df["code"].astype(str)))}
    t1_in = df["t1_p_in"].to_numpy(float)
    ao_m = np.column_stack([df[f"f_ao_{h}"].to_numpy(float) for h in range(8)])
    ac_m = np.column_stack([df[f"f_ac_{h}"].to_numpy(float) for h in range(8)])
    so_m = np.column_stack([df[f"f_sello_{h}"].to_numpy(np.int8) for h in range(8)])
    ht_m = np.column_stack([df[f"f_ht_{h}"].to_numpy(np.int8) for h in range(8)])
    dt_m = np.column_stack([df[f"f_dt_{h}"].astype(str).to_numpy() for h in range(8)])

    results = {}
    for rule_nm in ("SPIRAL_BREAK", "TP15_CLOSE", "SPIRAL_OR_TP15"):
        out_s = {}
        for split_lbl, lo_d, hi_d in [("IS_VAL", "2021-01-04", "2025-06-30"), ("VAULT", "2025-07-01", end_dt)]:
            sub_tr = tr_all[(tr_all["sig_date"] >= lo_d) & (tr_all["sig_date"] <= hi_d)]
            eq_b = eq_d = 1.0
            trig = 0
            for _, tr in sub_tr.iterrows():
                rb = float(tr["net_ret"])
                eq_b *= (1.0 + rb)
                cd6 = str(tr["code"]).zfill(6)
                idx = key_map.get((str(tr["sig_date"]), str(tr["code"])), -1)
                if idx < 0:
                    eq_d *= (1.0 + rb); continue
                pin = t1_in[idx]
                sell_h = 5
                for h in range(1, 5):  # close h=1..4 -> next open h+1 <= 5
                    dt_h = dt_m[idx, h]
                    is_brk = (dt_h, cd6) in brk_dates_codes
                    rc = (ac_m[idx, h] / pin - 1.0) if (np.isfinite(ac_m[idx, h]) and ac_m[idx, h] > 0) else 0.0
                    fire = False
                    if rule_nm == "SPIRAL_BREAK" and is_brk:
                        fire = True
                    elif rule_nm == "TP15_CLOSE" and h >= 2 and rc >= 0.15:
                        fire = True
                    elif rule_nm == "SPIRAL_OR_TP15" and (is_brk or (h >= 2 and rc >= 0.15)):
                        fire = True
                    if fire:
                        sell_h = h + 1
                        break
                if sell_h < 5:
                    sh = sell_h
                    while sh < 7 and (ht_m[idx, sh] == 0 or so_m[idx, sh] == 0):
                        sh += 1
                    if sh < 7 and so_m[idx, sh] == 1 and np.isfinite(ao_m[idx, sh]) and ao_m[idx, sh] > 0:
                        rd = (ao_m[idx, sh] / pin) * (1.0 - 0.0030) - 1.0
                        trig += 1
                    else:
                        rd = rb
                else:
                    rd = rb
                eq_d *= (1.0 + rd)
            ratio = eq_d / max(eq_b, 1e-9)
            out_s[split_lbl] = {"n": int(len(sub_tr)), "trig": int(trig), "base_h4_mult": round(eq_b, 4), "dyn_mult": round(eq_d, 4), "gain_pct": round((ratio - 1.0) * 100.0, 2)}
        passed = (out_s["VAULT"]["trig"] >= 3) and (out_s["VAULT"]["gain_pct"] >= 10.0) and (out_s["IS_VAL"]["gain_pct"] >= 0.0)
        results[rule_nm] = {**out_s, "passed_gate_3trig_10pct": bool(passed)}
        print(f"  [CM20 PairedExit {rule_nm:14s}] IS+VAL: trig={out_s['IS_VAL']['trig']} gain={out_s['IS_VAL']['gain_pct']:+.2f}% | VAULT: trig={out_s['VAULT']['trig']} base={out_s['VAULT']['base_h4_mult']:.4f}x -> dyn={out_s['VAULT']['dyn_mult']:.4f}x ({out_s['VAULT']['gain_pct']:+.2f}%) | PASS={passed}")
    return results


def run_cm20_base_ics() -> None:
    import pyarrow.parquet as pq
    from scorecards_20cm_thermo import compute_20cm_thermo_scorecards
    all_cols = pq.ParquetFile(W3_CACHE / "pool_20cm_is.parquet").schema.names
    light_cols = [c for c in all_cols if (not c.startswith("f_")) or c in ("f_dt_1", "f_dt_2", "f_dt_3", "f_dt_4")]
    df_light = pd.concat([pd.read_parquet(W3_CACHE / f"pool_20cm_{s}.parquet", columns=light_cols) for s in ("is", "val", "vault")], ignore_index=True)
    df_light = df_light.loc[:, ~df_light.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)
    sc_w2 = compute_20cm_thermo_scorecards(df_light, 0.85, 0.85)
    for c in sc_w2.columns:
        df_light[c] = sc_w2[c].to_numpy()
    del sc_w2
    sd_arr = df_light["sig_date"].astype(str).to_numpy()
    r_arr = pd.to_numeric(df_light["is_5d_t1o_ret"], errors="coerce").to_numpy(float)
    gate_tmp = get_cm20_gate(df_light)
    base_rows = _collect_factor_ics(df_light, sd_arr, gate_tmp, r_arr, "CM20")
    pd.DataFrame(base_rows).to_csv(W4B_DIR / "_tmp_factors_cm20_base.csv", index=False)
    keep = [c for c in ("sig_date", "code", "sc_final_eod", "sc_inst_eod", "sc_inst_t1o", "tie_thermo", "d1_amt_yi", "d1_fmv_yi", "t1o_gap_pct", "is_5d_t1o_ret", "f_dt_1", "f_dt_2", "f_dt_3", "f_dt_4") if c in df_light.columns]
    df_min = df_light[keep].copy()
    df_min["_gate"] = gate_tmp
    df_min.to_parquet(W4B_DIR / "_tmp_min_cm20.parquet", index=False)


def run_cm20_feats(end_dt: str) -> None:
    df_min = pd.read_parquet(W4B_DIR / "_tmp_min_cm20.parquet")
    sd_arr = df_min["sig_date"].astype(str).to_numpy()
    r_arr = pd.to_numeric(df_min["is_5d_t1o_ret"], errors="coerce").to_numpy(float)
    gate_tmp = df_min["_gate"].to_numpy(bool)

    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=end_dt)
    feats = ctx.attach_to_pool(df_min[["sig_date", "code"]], include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    factor_rows = _collect_factor_ics(feats, sd_arr, gate_tmp, r_arr, "CM20")
    for c in df_min.columns:
        if c not in ("sig_date", "code", "_gate"):
            feats[c] = df_min[c].to_numpy()
    ro = compute_cm20_readouts(feats)
    del feats; gc.collect()
    factor_rows.extend(_collect_factor_ics(ro, sd_arr, gate_tmp, r_arr, "CM20"))

    m_is, m_oos, m_vlt = sd_arr <= "2023-12-31", sd_arr >= "2024-01-01", sd_arr >= "2025-07-01"
    mono = {}
    for nm, sc_s in [("CM20_Base_T1O_H4", ro["sc_inst_t1o"]), ("CM20_W4B_H4_C5", ro["sc_w4b_cm20_h4_c5"]), ("CM20_W4B_H4_PureMR", ro["sc_w4b_cm20_h4_puremr"])]:
        df_m = pd.DataFrame({nm: sc_s.to_numpy(float), "ret": r_arr})
        mono[nm] = {
            "IS": ce.compute_monotonicity(df_m[m_is], nm, "ret"),
            "OOS_VAL_VAULT": ce.compute_monotonicity(df_m[m_oos], nm, "ret"),
            "VAULT_ONLY": ce.compute_monotonicity(df_m[m_vlt], nm, "ret"),
        }

    brk_dates_codes: list[list[str]] = []
    cand_mask = gate_tmp & (ro["sc_w4b_cm20_h4_c5"].to_numpy(float) >= 82.0)
    for idx_c in np.flatnonzero(cand_mask):
        cd6 = str(df_min["code"].iloc[idx_c]).zfill(6)
        for h in range(1, 5):
            dt_h = str(df_min[f"f_dt_{h}"].iloc[idx_c])
            if ctx.lookup_any_spiral_break(dt_h, cd6):
                brk_dates_codes.append([dt_h, cd6])

    ro.to_parquet(W4B_DIR / "_tmp_ro_cm20.parquet", index=False)
    (W4B_DIR / "_tmp_mono_cm20.json").write_text(json.dumps({"mono": mono, "brk": brk_dates_codes}, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(factor_rows).to_csv(W4B_DIR / "_tmp_factors_cm20_new.csv", index=False)


def run_cm20_sim(cal_df: pd.DataFrame, end_dt: str) -> dict[str, Any]:
    import pyarrow.parquet as pq
    print("\n================ [R10] Strategy 6: 20cm补涨 (CM20) VAULT Unboxing ================")
    all_cols = pq.ParquetFile(W3_CACHE / "pool_20cm_is.parquet").schema.names
    need_sim_cols = [c for c in all_cols if c.startswith("f_") or c in ("sig_date", "code", "ticker", "pit_name", "best_theme", "tie_thermo", "sc_final_eod", "sc_inst_eod", "sc_inst_t1o", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open", "t1o_gap_pct", "d1_amt_yi", "d1_fmv_yi", "is_5d_t1o_ret")]
    df = pd.concat([pd.read_parquet(W3_CACHE / f"pool_20cm_{s}.parquet", columns=need_sim_cols) for s in ("is", "val", "vault")], ignore_index=True)
    df = df.loc[:, ~df.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)
    ro = pd.read_parquet(W4B_DIR / "_tmp_ro_cm20.parquet")
    for c in ro.columns:
        df[c] = ro[c].to_numpy()
    del ro; gc.collect()

    meta_cm = json.loads((W4B_DIR / "_tmp_mono_cm20.json").read_text(encoding="utf-8"))
    brk_dates_codes = {(r[0], r[1]) for r in meta_cm["brk"]}
    mono = meta_cm["mono"]

    gate = get_cm20_gate(df)
    out_map = {
        "EOD_TP25_T15_60": ce.precompute_exit_outcomes(df, "EOD", E3_EXITS["TP25_T15_60"]),
        "OPEN_TP30_STALL3": ce.precompute_exit_outcomes(df, "OPEN", E3_EXITS["TP30_STALL3"]),
        "OPEN_CAUSAL_H3": compute_causal_open_h_outcomes(df, 3, "OPEN"),
        "OPEN_CAUSAL_H4": compute_causal_open_h_outcomes(df, 4, "OPEN"),
        "OPEN_OPENH7": compute_causal_open_h_outcomes(df, 7, "OPEN"),
    }

    specs = [
        # W2A EOD & T1O references
        ("CM20_W2A_Pure_EOD", "EOD", "TP25_T15_60", "sc_final_eod", 82.0),
        ("CM20_W4B_EOD_Trio", "EOD", "TP25_T15_60", "sc_w4b_cm20_eod_trio", 82.0),
        ("CM20_W4B_EOD_ParentH", "EOD", "TP25_T15_60", "sc_w4b_cm20_eod_parent_h", 82.0),
        ("CM20_W2A_Inst_EOD", "EOD", "TP25_T15_60", "sc_inst_eod", 81.0),
        ("CM20_W4B_IEOD_Trio", "EOD", "TP25_T15_60", "sc_w4b_cm20_ieod_trio", 81.0),
        ("CM20_W2A_Inst_T1O", "OPEN", "TP30_STALL3", "sc_inst_t1o", 84.0),
        ("CM20_W4B_T1O_W2AExit", "OPEN", "TP30_STALL3", "sc_w4b_cm20_h4_c5", 84.0),
        ("CM20_W2A_OpenH7", "OPEN", "OPENH7", "sc_inst_t1o", 84.0),
        ("CM20_W4B_OpenH7_C5", "OPEN", "OPENH7", "sc_w4b_cm20_h4_c5", 84.0),
        # Strict causal T+1 open buy / T+4/5 open sell
        ("CM20_Base_T1O_H3", "OPEN", "CAUSAL_H3", "sc_inst_t1o", 84.0),
        ("CM20_Base_T1O_H4", "OPEN", "CAUSAL_H4", "sc_inst_t1o", 84.0),
        ("CM20_W4B_H4_C5_840", "OPEN", "CAUSAL_H4", "sc_w4b_cm20_h4_c5", 84.0),
        ("CM20_W4B_H4_C5_845", "OPEN", "CAUSAL_H4", "sc_w4b_cm20_h4_c5", 84.5),
        ("CM20_W4B_H4_C4_840", "OPEN", "CAUSAL_H4", "sc_w4b_cm20_h4_c4", 84.0),
        ("CM20_W4B_H4_PureMR_840", "OPEN", "CAUSAL_H4", "sc_w4b_cm20_h4_puremr", 84.0),
        ("CM20_W4B_H4_ParentH_840", "OPEN", "CAUSAL_H4", "sc_w4b_cm20_parent_h", 84.0),
    ]
    res_map: dict[str, Any] = {}
    for nm, bm, ek, sc_c, thr in specs:
        res_map[nm] = eval_d15_suite(df, out_map, cal_df, bm, ek, sc_c, thr, "tie_thermo", gate, cd_stop=0, end_date=end_dt)
        m30 = res_map[nm]["metrics"]["30bps"]
        m120 = res_map[nm]["metrics"]["120bps"]
        print(
            f"  {nm:24s} | IS={m30['IS']['mult']:.4f}x({m30['IS']['n']}) VAL924={m30['VAL_EX924']['mult']:.4f}x({m30['VAL_EX924']['n']}) "
            f"VAULT={m30['VAULT']['mult']:.4f}x({m30['VAULT']['n']},ex3={m30['VAULT']['ex3_mult']:.3f}x) "
            f"FULL={m30['FULL_21_26']['mult']:.4f}x(MDD={m30['FULL_21_26']['mdd_pct']}%,120={m120['FULL_21_26']['mult']:.4f}x,ex3={m30['FULL_21_26']['ex3_mult']:.4f}x)"
        )

    bh4 = res_map["CM20_Base_T1O_H4"]["metrics"]["30bps"]
    beod = res_map["CM20_W2A_Pure_EOD"]["metrics"]["30bps"]
    grids = {
        "CM20_W4B_H4_C5_840": _grid15_r10(df, out_map, cal_df, "OPEN", "CAUSAL_H4", "sc_inst_t1o", "delta_cm20_c5", 84.0, "tie_thermo", gate, 0, bh4["FULL_21_26"]["mult"], bh4["VAULT"]["mult"], end_dt, compute_cm20_with_weight),
        "CM20_W4B_H4_C4_840": _grid15_r10(df, out_map, cal_df, "OPEN", "CAUSAL_H4", "sc_inst_t1o", "delta_cm20_c4", 84.0, "tie_thermo", gate, 0, bh4["FULL_21_26"]["mult"], bh4["VAULT"]["mult"], end_dt, compute_cm20_with_weight),
        "CM20_W4B_H4_PureMR_840": _grid15_r10(df, out_map, cal_df, "OPEN", "CAUSAL_H4", "sc_inst_t1o", "delta_cm20_puremr", 84.0, "tie_thermo", gate, 0, bh4["FULL_21_26"]["mult"], bh4["VAULT"]["mult"], end_dt, compute_cm20_with_weight),
        "CM20_W4B_EOD_Trio": _grid15_r10(df, out_map, cal_df, "EOD", "TP25_T15_60", "sc_final_eod", "delta_cm20_eod_trio", 82.0, "tie_thermo", gate, 0, beod["FULL_21_26"]["mult"], beod["VAULT"]["mult"], end_dt, compute_cm20_with_weight),
    }
    for gk, gv in grids.items():
        print(f"  [G15 {gk}] full_min={gv['full_min']:.3f}x med={gv['full_med']:.3f}x vlt_min={gv['vault_min']:.3f}x med={gv['vault_med']:.3f}x beats_both={gv['beats_both']}/15")

    paired_exits = _paired_cm20_vault_check(df, cal_df, gate, "sc_w4b_cm20_h4_c5", 84.0, end_dt, brk_dates_codes)

    best_cm_tr = res_map["CM20_W4B_H4_C5_840"]["sim30"]["trades"]
    best_cm_tr.to_csv(W4B_DIR / "trades_20cm_best.csv", index=False)
    vt_audit = audit_vault_trades(best_cm_tr)

    out_obj = {
        "frozen_spec": CM20_FROZEN_SPEC,
        "tracks": {k: _clean_d15_metrics(v) for k, v in res_map.items()},
        "grid15": grids,
        "paired_causal_exits": paired_exits,
        "monotonicity": mono,
        "vault_audit_primary": vt_audit,
    }
    del df, out_map, res_map; gc.collect()
    return out_obj


def main() -> None:
    import argparse
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "erbo_base", "erbo_feats", "erbo_sim", "cm20_base", "cm20_feats", "cm20_sim"), default="all")
    args = ap.parse_args()

    t0 = time.time()
    cal_df = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")
    end_dt = str(cal_df["date"].max())[:10]

    if args.part == "erbo_base":
        run_erbo_base_ics()
        rss = w4f.rss_mb()
        print(f"[Part ERBO Base] Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
        assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
        return
    if args.part == "erbo_feats":
        run_erbo_feats(end_dt)
        rss = w4f.rss_mb()
        print(f"[Part ERBO Feats] Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
        assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
        return
    if args.part == "erbo_sim":
        erbo_obj = run_erbo_sim(cal_df, end_dt)
        (W4B_DIR / "_tmp_r10_erbo.json").write_text(json.dumps(erbo_obj, ensure_ascii=False), encoding="utf-8")
        rss = w4f.rss_mb()
        print(f"[Part ERBO Sim] Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
        assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
        return
    if args.part == "cm20_base":
        run_cm20_base_ics()
        rss = w4f.rss_mb()
        print(f"[Part CM20 Base] Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
        assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
        return
    if args.part == "cm20_feats":
        run_cm20_feats(end_dt)
        rss = w4f.rss_mb()
        print(f"[Part CM20 Feats] Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
        assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
        return
    if args.part == "cm20_sim":
        cm20_obj = run_cm20_sim(cal_df, end_dt)
        (W4B_DIR / "_tmp_r10_cm20.json").write_text(json.dumps(cm20_obj, ensure_ascii=False), encoding="utf-8")
        rss = w4f.rss_mb()
        print(f"[Part CM20 Sim] Time={time.time()-t0:.2f}s | Peak RSS={rss:.1f} MB")
        assert rss <= 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
        return

    for p in ("erbo_base", "erbo_feats", "erbo_sim", "cm20_base", "cm20_feats", "cm20_sim"):
        subprocess.run([sys.executable, __file__, "--part", p], check=True)
    erbo_obj = json.loads((W4B_DIR / "_tmp_r10_erbo.json").read_text(encoding="utf-8"))
    cm20_obj = json.loads((W4B_DIR / "_tmp_r10_cm20.json").read_text(encoding="utf-8"))
    atlas_df = pd.concat([
        pd.read_csv(W4B_DIR / f"_tmp_factors_{fn}.csv")
        for fn in ("erbo_base", "erbo_new", "cm20_base", "cm20_new")
    ], ignore_index=True)
    atlas_df.to_csv(W4B_DIR / "factor_atlas_200plus.csv", index=False)
    for tmp in (
        "_tmp_r10_erbo.json", "_tmp_r10_cm20.json",
        "_tmp_factors_erbo_base.csv", "_tmp_factors_erbo_new.csv",
        "_tmp_factors_cm20_base.csv", "_tmp_factors_cm20_new.csv",
        "_tmp_min_erbo.parquet", "_tmp_min_cm20.parquet",
        "_tmp_ro_erbo.parquet", "_tmp_ro_cm20.parquet",
        "_tmp_mono_erbo.json", "_tmp_mono_cm20.json",
    ):
        (W4B_DIR / tmp).unlink(missing_ok=True)

    out = {
        "as_of_date": end_dt,
        "erbo": erbo_obj,
        "cm20": cm20_obj,
        "n_unique_pit_factors": int(atlas_df["factor"].nunique()),
        "n_unique_raw_cols": int(atlas_df["raw_col"].nunique()),
    }
    (W4B_DIR / "r10_standalone_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    rss = w4f.rss_mb()
    print(f"\n[Step 3 R10 Standalone Done] Unique Factors={out['n_unique_pit_factors']} (raw={out['n_unique_raw_cols']}) | Time={time.time()-t0:.2f}s | Parent RSS={rss:.1f} MB")


if __name__ == "__main__":
    main()
