#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5_r5_to_r8_merge_and_exits.py — Strict IS+VAL (<= 2025-06-30, ZERO VAULT)
Rounds 5-8: Refined De-Mining & Zero-Cliff Readouts, Conditional Arbitration,
Drought-Gated ERBO/CM20 Complementary Merging, and Paired+Merged Dynamic Exits.

Zero yfinance (D12). Zero fwd_* columns. Peak RSS <= 1800 MB.
"""
from __future__ import annotations

import gzip
import json
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = Path(__file__).resolve().parent
if str(W5_DIR) not in sys.path:
    sys.path.insert(0, str(W5_DIR))

import w5_sim_engine as sim_e  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import w3b_r1_to_r9 as r19  # noqa: E402
import readout_s3_mainwave as rs3w  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402

CACHE_DIR = W5_DIR / "_cache"
IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def build_refined_readouts() -> dict[str, Any]:
    """Refined specs informed strictly by IS+VAL anatomy (zero Kunlun/S2 false cuts)."""
    return {
        "S1": {
            "S1_Orig": [],
            # Gentle De-Mining + Soft Siphon/Sp2 penalty (S1 Top- was t2_sw2_sp2 & t1_dist_ma60)
            "S1_DM_Sp2Reg": [
                {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_reg5d", "kind": "ramp_neg", "lo": 1.0, "hi": 4.0, "w": 1.5, "fill": 0.0},
                {"col": "t2_sw2_sp2", "kind": "ramp_inv_neg", "lo": -0.40, "hi": -0.10, "w": 1.2, "fill": 0.0},
            ],
        },
        "S2": {
            "S2_2B": [],
            "S2_DM_SoftExt": [
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.055, "hi": 0.105, "w": 0.50, "fill": 0.03},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.45, "fill": 0.0},
                {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0012, "hi": 0.0030, "w": 0.40, "fill": 0.0003},
            ],
            "S2_DM_TurnSoft": [
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.055, "hi": 0.105, "w": 0.45, "fill": 0.03},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.45, "fill": 0.0},
                {"col": "t1_turn_20d_mean", "kind": "ramp_neg", "lo": 14.0, "hi": 26.0, "w": 0.35, "fill": 5.0},
            ],
        },
        "S3": {
            "S3_Orig": [],
            # Fixed zero-cliff De-Mining: high lo on ir_z60 (1.5) & other_top1 (0.062) so Kunlun (sc=121, irz=0.52, top1=4.6%) stays untouched!
            "S3_DM_ZeroCliff": [
                {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
                {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 1.5, "hi": 3.0, "w": 2.2, "fill": 0.0},
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.062, "hi": 0.105, "w": 1.8, "fill": 0.03},
                {"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 44.0, "w": 2.0, "fill": 10.0},
                {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.0, "w": 1.8, "fill": 0.05},
            ],
            "S3_DM_ZeroCliff_Brk": [
                {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
                {"col": "t2_bsub_brk", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
                {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 1.5, "hi": 3.0, "w": 2.2, "fill": 0.0},
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.062, "hi": 0.105, "w": 1.8, "fill": 0.03},
                {"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 44.0, "w": 2.0, "fill": 10.0},
                {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.0, "w": 1.8, "fill": 0.05},
            ],
            "S3_DM_PureSafe4": [
                {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 44.0, "w": 2.0, "fill": 10.0},
                {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.0, "w": 1.8, "fill": 0.05},
            ],
        },
        "S4": {
            "S4_2B": [],
            "S4_DM_Poison": [
                {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
                {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
                {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.03, "hi": 0.10, "w": 2.0, "fill": 0.0},
                {"col": "t2_sw2_us_ret1", "kind": "ramp_inv_neg", "lo": -0.025, "hi": -0.005, "w": 1.5, "fill": 0.0},
                {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 12.0, "hi": 28.0, "w": 1.8, "fill": 0.0},
            ],
        },
    }


def eval_isval_all4(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    dfs: dict[str, pd.DataFrame],
    sc_cols: dict[str, str],
    hold_cfg: dict[str, Any],
    exit_cfg: dict[str, Any],
    slim_ctx: dict[str, Any] | None = None,
    base_thrs: dict[str, float] | None = None,
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "ERBO", "CM20"),
    arb_mode: str = "PRIO",
    arb_params: dict[str, Any] | None = None,
    swing_sigs: dict[str, dict[int, list[dict[str, Any]]]] | None = None,
    active_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    idle_fill_fams: tuple[str, ...] = (),
    swing_min_flat_days: int = 0,
    elite_col_s3: str | None = None,
) -> dict[str, Any]:
    th0 = base_thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
    grid = []
    for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
        th = {k: v + off for k, v in th0.items()}
        qq = {
            f: sim_e.build_fam_queue_w5(
                dfs[f], f, hub, sc_cols[f], th[f],
                elite_col=(elite_col_s3 if f == "S3" else None),
                end_cutoff=VAL_HI,
            )
            for f in ("S1", "S2", "S3", "S4")
        }
        r = sim_e.run_w5_sim(
            hub, siphon, qq, tags, swing_sigs, active_fams,
            IS_LO, VAL_HI, 30.0, "fusion", th, hold_cfg, exit_cfg, slim_ctx,
            prio_order=prio_order, arb_mode=arb_mode, arb_params=arb_params,
            idle_fill_fams=idle_fill_fams, swing_min_flat_days=swing_min_flat_days,
        )
        assert r["trades"]["entry_date"].max() <= VAL_HI
        mi = w3e.slice_7metrics(r, IS_LO, IS_HI)
        mv = w3e.slice_7metrics(r, VAL_LO, VAL_HI, exclude_924=True)
        mc = w3e.slice_7metrics(r, IS_LO, VAL_HI, exclude_924=True)
        grid.append({
            "off": off, "is": mi["mult"], "val": mv["mult"], "comb": mc["mult"],
            "mdd_iv": mc["mdd_pct"], "n_iv": mc["n"], "res": r if off == 0.0 else None,
        })
    c0 = [g for g in grid if g["off"] == 0.0][0]
    r0 = c0["res"]
    tr = r0["trades"]
    return {
        "is": c0["is"], "val": c0["val"], "comb": c0["comb"],
        "mdd_iv": c0["mdd_iv"], "n_iv": c0["n_iv"],
        "counts": tr["strat"].value_counts().to_dict() if not tr.empty else {},
        "all4_is_min": round(min(g["is"] for g in grid), 4),
        "all4_val_min": round(min(g["val"] for g in grid), 4),
        "all4_comb_min": round(min(g["comb"] for g in grid), 4),
        "all4_comb_med": round(float(np.median([g["comb"] for g in grid])), 4),
        "all4_worst_mdd": round(min(g["mdd_iv"] for g in grid), 2),
        "res0": r0,
    }


def paired_exit_isolation(
    base_trades: pd.DataFrame,
    hub: dict[str, Any],
    siphon: dict[str, Any],
    slim_ctx: dict[str, Any],
    holds: dict[str, int],
    exit_cfg: dict[str, Any],
    hold_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict locked-entry paired exit ratio in IS and VAL_EX924 (zero slot domino)."""
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ao, ac = hub["ao"], hub["ac_ff"]
    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    mkt_bull_arr = eng.build_ew_regime(siphon, hub)
    b_is, n_is, b_va, n_va = [], [], [], []
    trig_is, trig_va = 0, 0
    for row in base_trades.itertuples(index=False):
        ed = str(row.entry_date)
        if "2024-09-24" <= ed <= "2024-10-10":
            continue
        ent_t = d2i.get(ed, -1)
        sig_t = d2i.get(str(row.signal_date), -1)
        m = t2m.get(str(row.ticker), -1)
        if ent_t < 0 or m < 0:
            continue
        fam = str(row.strat)
        bh = holds[fam]
        px_in = float(ao[ent_t, m])
        if not np.isfinite(px_in) or px_in <= 0:
            continue
        ex_t_b = min(ent_t + bh, T - 1)
        while ex_t_b < T - 1 and not (hub["ht"][ex_t_b, m] and hub["sellable_open_v3"][ex_t_b, m]):
            ex_t_b += 1
        br = (float(ao[ex_t_b, m]) * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0

        is20 = bool(int(hub["board_id"][m]) in (2, 3))
        bull = bool(mkt_bull_arr[sig_t]) if 0 <= sig_t < len(mkt_bull_arr) else True
        hb, hm, hx = eng.resolve_structural_hold(fam, float(row.score), 118.0 if fam in ("S3", "S4") else (91.0 if fam == "S2" else 125.0), is20, bull, hold_cfg or {"mode": "FIXED", "holds": holds})
        if fam == "S4" and bull and hold_cfg and "s4_bull_hold" in hold_cfg:
            hb = int(hold_cfg["s4_bull_hold"])
        pos_mock = {
            "kind": "V3", "strat": fam, "m": m, "sig_t": sig_t, "ent_t": ent_t,
            "px_in": px_in, "last_ac": px_in, "peak_close": 0.0,
            "H_base": hb, "H_mid": hm, "H_max": hx,
        }
        ex_t_n = ex_t_b
        for td in range(ent_t, min(ent_t + max(hx + 4, 30), T - 1)):
            trig, rsn = sim_e.eval_w5_t2_exit(pos_mock, td, hub, siphon, slim_ctx, exit_cfg)
            if trig:
                tx = td + 1
                while tx < T - 1 and not (hub["ht"][tx, m] and hub["sellable_open_v3"][tx, m]):
                    tx += 1
                ex_t_n = tx
                break
        nr = (float(ao[ex_t_n, m]) * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
        if ed <= IS_HI:
            b_is.append(br); n_is.append(nr)
            if ex_t_n != ex_t_b:
                trig_is += 1
        else:
            b_va.append(br); n_va.append(nr)
            if ex_t_n != ex_t_b:
                trig_va += 1
    p_is = float(np.prod(1.0 + np.array(n_is)) / max(np.prod(1.0 + np.array(b_is)), 1e-6)) if b_is else 1.0
    p_va = float(np.prod(1.0 + np.array(n_va)) / max(np.prod(1.0 + np.array(b_va)), 1e-6)) if b_va else 1.0
    return {"paired_is": round(p_is, 4), "paired_val": round(p_va, 4), "paired_comb": round(p_is * p_va, 4), "trig_is": trig_is, "trig_val": trig_va}


def main() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    with gzip.open(CACHE_DIR / "w5_slim_t2_iv.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(CACHE_DIR / f"w5_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    df_eb = pd.read_parquet(CACHE_DIR / "w5_iv_erbo.parquet")
    df_cm = pd.read_parquet(CACHE_DIR / "w5_iv_cm20.parquet")
    tags = eng.load_mapped_tags(hub, dfs)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_2a_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_orig"] = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = sim_e.gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    is_20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(np.float64)
    lhasa10 = r19.pwl(sim_e.gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_w3b_lhasa20"] = dfs["S2"]["sc_2b"] + np.where(is_20_s2 > 0.5, lhasa10, 0.3 * lhasa10)

    dfs["S3"]["sc_orig"] = sim_e.gcol(dfs["S3"], "score", np.nan)
    dfs["S3"]["sc_2a"] = harn.score_from_terms(dfs["S3"], "score", s3_2a_t, 1.0)
    _, dfs["S3"]["sc_w3b_sec"] = r19.score_s3_w3b(dfs["S3"], s3_2a_t, 1.0)
    dfs["S3"]["sc_w4a_antichoke"] = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec("B"), 1.0)
    dfs["S3"]["w5_elite_q12"] = (sim_e.gcol(dfs["S3"], "t2_q1q2_nobrk", 0.0) > 0.5).astype(np.float64)

    dfs["S4"]["sc_orig_raw"] = sim_e.gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)

    specs = build_refined_readouts()
    for fam, bcol in [("S1", "sc_orig"), ("S2", "sc_2b"), ("S3", "sc_orig"), ("S4", "sc_2b")]:
        for nm, tms in specs[fam].items():
            if tms:
                dfs[fam][f"w5sc_{nm}"] = sim_e.apply_pure_demine(dfs[fam], bcol, tms, 1.0)
    for nm, tms in specs["S3"].items():
        if tms:
            dfs["S3"][f"w5sc_{nm}_2A"] = sim_e.apply_pure_demine(dfs["S3"], "sc_2a", tms, 1.0)
            dfs["S3"][f"w5sc_{nm}_W3B"] = sim_e.apply_pure_demine(dfs["S3"], "sc_w3b_sec", tms, 1.0)
    dfs["S2"]["w5sc_S2_Lhasa20_DM"] = sim_e.apply_pure_demine(dfs["S2"], "sc_w3b_lhasa20", specs["S2"]["S2_DM_SoftExt"], 1.0)

    base_sc = {"S1": "sc_orig", "S2": "sc_2b", "S3": "sc_orig", "S4": "sc_2b"}
    holds0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}
    hcfg0 = {"mode": "FIXED", "holds": holds0}
    ecfg0 = {"mode": "FIXED"}

    all_exps: dict[str, Any] = {}

    print("=== R5: ZERO-CLIFF PURE DE-MINING & CONDITIONAL ARBITRATION (IS+VAL STRICT) ===")
    p1 = eval_isval_all4(hub, siphon, tags, dfs, base_sc, hcfg0, ecfg0)
    all_exps["P1_Base"] = {k: v for k, v in p1.items() if k != "res0"}
    print(f"  {'P1_Base':30s} | IS={p1['is']:5.2f} VAL={p1['val']:5.2f} Comb={p1['comb']:6.2f} | all4(ISmin={p1['all4_is_min']:.2f}, VALmin={p1['all4_val_min']:.2f}, Cmin={p1['all4_comb_min']:5.2f}, Cmed={p1['all4_comb_med']:5.2f}) | mdd={p1['mdd_iv']}%")

    r5_configs = [
        ("S3_DM_ZeroCliff", {**base_sc, "S3": "w5sc_S3_DM_ZeroCliff"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("S3_DM_ZeroCliff_Brk", {**base_sc, "S3": "w5sc_S3_DM_ZeroCliff_Brk"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("S3_DM_PureSafe4", {**base_sc, "S3": "w5sc_S3_DM_PureSafe4"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("S3_DM_ZC_S2_Lhasa20", {**base_sc, "S2": "sc_w3b_lhasa20", "S3": "w5sc_S3_DM_ZeroCliff"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("S3_DM_ZC_S2_DM_Soft", {**base_sc, "S2": "w5sc_S2_DM_SoftExt", "S3": "w5sc_S3_DM_ZeroCliff"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("S3_DM_ZC_S2_L20DM", {**base_sc, "S2": "w5sc_S2_Lhasa20_DM", "S3": "w5sc_S3_DM_ZeroCliff"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("S3_DM_ZC_S4_DM", {**base_sc, "S3": "w5sc_S3_DM_ZeroCliff", "S4": "w5sc_S4_DM_Poison"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("S1_DM_S3_DM_S4_DM", {**base_sc, "S1": "w5sc_S1_DM_Sp2Reg", "S3": "w5sc_S3_DM_ZeroCliff", "S4": "w5sc_S4_DM_Poison"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("ALL4_DM_ZeroCliff_L20", {"S1": "w5sc_S1_DM_Sp2Reg", "S2": "w5sc_S2_Lhasa20_DM", "S3": "w5sc_S3_DM_ZeroCliff", "S4": "w5sc_S4_DM_Poison"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        # Conditional Arbitration for S3 (2A / W3B_SEC / Orig) vs S2!
        ("Cond_S2overS3_2A_hi121", {**base_sc, "S3": "sc_2a"}, ("S1", "S3", "S2", "S4"), "COND_S2_OVER_S3", {"s3_hi": 121.0, "s2_hi": 92.2}, None),
        ("Cond_S2overS3_W3B_hi121", {**base_sc, "S3": "sc_w3b_sec"}, ("S1", "S3", "S2", "S4"), "COND_S2_OVER_S3", {"s3_hi": 121.0, "s2_hi": 92.2}, None),
        ("Cond_S2overS3_W3B_Q12", {**base_sc, "S3": "sc_w3b_sec"}, ("S1", "S3", "S2", "S4"), "S1_S2_S3_S4_ELITE", None, "w5_elite_q12"),
        ("Cond_S2overS3_OrigDM_Q12", {**base_sc, "S3": "w5sc_S3_DM_ZeroCliff"}, ("S1", "S3", "S2", "S4"), "S1_S2_S3_S4_ELITE", None, "w5_elite_q12"),
        ("S3_W3B_DM_ZeroCliff", {**base_sc, "S3": "w5sc_S3_DM_ZeroCliff_W3B"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
        ("S3_2A_DM_ZeroCliff", {**base_sc, "S3": "w5sc_S3_DM_ZeroCliff_2A"}, ("S1", "S3", "S2", "S4"), "PRIO", None, None),
    ]
    for nm, sc_m, pr, am, ap, ec3 in r5_configs:
        ev = eval_isval_all4(hub, siphon, tags, dfs, sc_m, hcfg0, ecfg0, prio_order=pr, arb_mode=am, arb_params=ap, elite_col_s3=ec3)
        all_exps[nm] = {k: v for k, v in ev.items() if k != "res0"}
        print(f"  {nm:30s} | IS={ev['is']:5.2f} VAL={ev['val']:5.2f} Comb={ev['comb']:6.2f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, Cmin={ev['all4_comb_min']:5.2f}, Cmed={ev['all4_comb_med']:5.2f}) | mdd={ev['mdd_iv']}%")

    print("\n=== R6: COMPLEMENTARY MERGING OF ERBO W4B & CM20 W4B H4 WITH DROUGHT + T2 GATES (IS+VAL) ===")
    g_eb_base = df_eb["_gate"].to_numpy(bool)
    g_cm_base = df_cm["_gate"].to_numpy(bool)
    g_eb_q12 = g_eb_base & (sim_e.gcol(df_eb, "mr_any_q1q2") > 0.5) & (sim_e.gcol(df_eb, "mr_any_brk") < 0.5)
    g_eb_ma20 = g_eb_base & (sim_e.gcol(df_eb, "sfc_dist_ma20", -1.0) > 0.0) & (sim_e.gcol(df_eb, "mr_any_brk") < 0.5)
    g_cm_q12 = g_cm_base & (sim_e.gcol(df_cm, "mr_any_q1q2") > 0.5) & (sim_e.gcol(df_cm, "mr_any_brk") < 0.5)

    swing_configs = [
        ("P1_Plus_EB915_H4_F0", "ERBO", "sc_w4b_erbo_base", 91.5, g_eb_base, 4, 0),
        ("P1_Plus_EB915_H4_F5", "ERBO", "sc_w4b_erbo_base", 91.5, g_eb_base, 4, 5),
        ("P1_Plus_EB925_H4_F0", "ERBO", "sc_w4b_erbo_base", 92.5, g_eb_base, 4, 0),
        ("P1_Plus_EB925_H4_F5", "ERBO", "sc_w4b_erbo_base", 92.5, g_eb_base, 4, 5),
        ("P1_Plus_EB905_Q12_H4_F3", "ERBO", "sc_w4b_erbo_base", 90.5, g_eb_q12, 4, 3),
        ("P1_Plus_EB915_MA20_H3_F5", "ERBO", "sc_w4b_erbo_base", 91.5, g_eb_ma20, 3, 5),
        ("P1_Plus_CM865_H2_F0", "CM20", "sc_w4b_cm20_h4_c5", 86.5, g_cm_base, 2, 0),
        ("P1_Plus_CM865_H2_F5", "CM20", "sc_w4b_cm20_h4_c5", 86.5, g_cm_base, 2, 5),
        ("P1_Plus_CM875_H3_F3", "CM20", "sc_w4b_cm20_h4_c5", 87.5, g_cm_base, 3, 3),
        ("P1_Plus_CM875_H2_F5", "CM20", "sc_w4b_cm20_h4_c5", 87.5, g_cm_base, 2, 5),
        ("P1_Plus_CM885_H2_F0", "CM20", "sc_w4b_cm20_h4_c5", 88.5, g_cm_base, 2, 0),
        ("P1_Plus_CM855_Q12_H2_F5", "CM20", "sc_w4b_cm20_h4_c5", 85.5, g_cm_q12, 2, 5),
    ]
    for nm, fam_s, col_s, thr_s, g_s, h_s, f_s in swing_configs:
        df_sw = df_eb if fam_s == "ERBO" else df_cm
        sq = {fam_s: eng.build_causal_swing_queue(df_sw, hub, fam_s, col_s, thr_s - 2.0, "tie_thermo", g_s, "OPEN", VAL_HI)}
        th_sw = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
        th_sw[fam_s] = thr_s
        hc_sw = {"mode": "FIXED", "holds": {**holds0, fam_s: h_s}}
        ev = eval_isval_all4(
            hub, siphon, tags, dfs, base_sc, hc_sw, ecfg0,
            base_thrs=th_sw, swing_sigs=sq,
            active_fams=("S1", "S2", "S3", "S4", fam_s),
            idle_fill_fams=(fam_s,), swing_min_flat_days=f_s,
        )
        all_exps[nm] = {k: v for k, v in ev.items() if k != "res0"}
        cnt_sw = ev["counts"].get(fam_s, 0)
        print(f"  {nm:30s} | IS={ev['is']:5.2f} VAL={ev['val']:5.2f} Comb={ev['comb']:6.2f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, Cmin={ev['all4_comb_min']:5.2f}, Cmed={ev['all4_comb_med']:5.2f}) | {fam_s}={cnt_sw}")

    print("\n=== R7: DYNAMIC EXITS & S4 HOLD-SPLIT ON P1 (PAIRED ISOLATION + FULL MERGED IS+VAL) ===")
    p1_trades_iv = p1["res0"]["trades"]
    h_s4sp = {
        "mode": "SPLIT",
        "hi_gap": {"S1": 6.0, "S2": 4.9, "S3": 3.1, "S4": 4.5, "ERBO": 3.5, "CM20": 5.0},
        "s2_weak_h": 10, "s2_hi20_h": 10, "s2_mid_h": 10, "s2_lo10_h": 10, "s2_mid": 5, "s2_max": 16,
        "s3_hi_h": 10, "s3_lo_h": 10, "s3_mid": 5, "s3_max": 16,
        "s4_bull_lo_h": 15, "s4_bull_h": 16, "s4_weak_h": 20, "s4_mid": 8, "s4_max": 25,
        "erbo_hi_h": 7, "erbo_lo_h": 7, "erbo_mid": 4, "erbo_max": 12,
        "cm20_hi_h": 7, "cm20_lo_h": 7, "cm20_mid": 3, "cm20_max": 12,
    }
    # Override S1 hold in SPLIT to 15 (Wait: resolve_structural_hold hardcodes S1=40 in SPLIT! So let's keep FIXED or pass explicit S1=15!)
    exit_tests = [
        ("Hold_S4_Bull15_Weak20", {"mode": "FIXED", "holds": holds0, "s4_bull_hold": 15}, {"mode": "FIXED"}),
        ("Hold_S4_Bull16_Weak20", {"mode": "FIXED", "holds": holds0, "s4_bull_hold": 16}, {"mode": "FIXED"}),
        ("Exit_W3B_C2_Harv15_Sip36", hcfg0, {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}),
        ("Exit_W3B_C2_Harv15_Sip42", hcfg0, {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 42.0}),
        ("Exit_W3B_C1_Fat25Clx", hcfg0, {"mode": "SELF_ONLY", "tail_on": False, "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}),
        ("Exit_W3B_C3_SipMod", hcfg0, {"mode": "SELF_ONLY", "tail_on": False, "fat_arm": 0.25, "fat_keep": 0.75, "sip_mod": True, "climax_fat": True}),
        ("Exit_W5_T2_HarvBrk", hcfg0, {"mode": "W5_T2_HARV_BRK"}),
        ("Exit_W5_T2_S1Adapt", hcfg0, {"mode": "W5_T2_S1_ADAPT"}),
        ("Exit_W5_Hybrid_HarvSip", hcfg0, {"mode": "W5_HYBRID_HARV_SIP", "w3b_cfg": {"mode": "SELF", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}}),
    ]
    for nm, hc_e, ec_e in exit_tests:
        pr = paired_exit_isolation(p1_trades_iv, hub, siphon, slim_ctx, holds0, ec_e, hc_e)
        ev = eval_isval_all4(hub, siphon, tags, dfs, base_sc, hc_e, ec_e, slim_ctx=slim_ctx)
        all_exps[nm] = {**{k: v for k, v in ev.items() if k != "res0"}, "paired": pr}
        print(f"  {nm:26s} | Paired(IS={pr['paired_is']:.3f},VAL={pr['paired_val']:.3f},C={pr['paired_comb']:.3f},tr={pr['trig_is']}+{pr['trig_val']}) | Merged: IS={ev['is']:5.2f} VAL={ev['val']:5.2f} Comb={ev['comb']:6.2f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, Cmin={ev['all4_comb_min']:5.2f}, Cmed={ev['all4_comb_med']:5.2f})")

    (CACHE_DIR / "r5_r8_isval_summary.json").write_text(json.dumps(all_exps, indent=2), encoding="utf-8")
    print(f"\n[R5..R8 Done] elapsed={time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0


if __name__ == "__main__":
    main()
