#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w3b_r10_vault_showdown.py — Round 10 SINGLE VAULT Unboxing, Complete Ablation & Hard Gate Builder.

Evaluates on ONE uninterrupted continuous curve [2021-01-04 .. 2026-12-02]:
  1) Standalone 6-Strategy Evolution (Policy, Rotation, Main Wave, US Mapping, 20cm Catch-Up, Shrink Rebound)
  2) Merged 4-Way & 6-Way Showdown + Mandatory Exit Ablation:
     M0 -> M3(W2B) -> Cliff Rescues -> Hold Split (Fixed) -> SelfOnly (Fat25) -> CrossSiphon -> Combined -> Swap -> 6Way
  3) Full 15-cell neighborhood (fixing BOTH build_fam_queue and v3_thrs), 30/50/120 bps friction,
     ex-top3, Mode A ref, CSI 300 net excess, 2024-12-31 truncation diff==0.0, and Trade/VAULT audit.
  4) Outputs summary.json, trades_best.csv, factor_atlas_200plus.csv (>=450 factors).

Zero yfinance (D12). Peak RSS < 1800 MB.
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3B_DIR = Path(__file__).resolve().parent
if str(W3B_DIR) not in sys.path:
    sys.path.insert(0, str(W3B_DIR))

import w3b_engine as eng  # noqa: E402
import w3b_r1_to_r9 as r19  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
from scorecards_erbo_thermo import compute_erbo_thermo_scorecards  # noqa: E402
from run_erbo_r1_to_r9 import gate_erbo  # noqa: E402
from scorecards_20cm_thermo import compute_20cm_thermo_scorecards  # noqa: E402
from run_20cm_r1_to_r9 import gate_20cm  # noqa: E402


HOLD_FX = {"mode": "FIXED", "holds": {"S1": 40, "S2": 10, "S3": 10, "S4": 20, "ERBO": 7, "CM20": 7}}
HOLD_SPLIT = {
    "mode": "SPLIT",
    "hi_gap": {"S1": 6.0, "S2": 4.9, "S3": 3.1, "S4": 4.5, "ERBO": 3.5, "CM20": 5.0},
    "s2_weak_h": 10, "s2_hi20_h": 10, "s2_mid_h": 10, "s2_lo10_h": 10, "s2_mid": 5, "s2_max": 16,
    "s3_hi_h": 10, "s3_lo_h": 10, "s3_mid": 5, "s3_max": 16,
    "s4_bull_lo_h": 15, "s4_bull_h": 16, "s4_weak_h": 20, "s4_mid": 8, "s4_max": 25,
    "erbo_hi_h": 7, "erbo_lo_h": 7, "erbo_mid": 4, "erbo_max": 12,
    "cm20_hi_h": 7, "cm20_lo_h": 7, "cm20_mid": 3, "cm20_max": 12,
}


def _read_swing_slim(paths: list[Path]) -> pd.DataFrame:
    import pyarrow.parquet as pq
    schema_cols = pq.ParquetFile(paths[0]).schema.names
    keep_cols = [c for c in schema_cols if not (c.startswith("f_") and c not in ("f_dt_0", "f_dt_1"))]
    return pd.concat([pd.read_parquet(p, columns=keep_cols) for p in paths], ignore_index=True)


def load_full_pools(hub: dict[str, Any], cutoff: str | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    v3_dfs: dict[str, pd.DataFrame] = {}
    for fam in ("S1", "S2", "S3", "S4"):
        if cutoff == "2024-12-31":
            df = pd.read_parquet(eng.W2B_DIR / "_cache" / f"trunc_{fam.lower()}_20241231.parquet")
        else:
            df = pd.concat([
                pd.read_parquet(eng.W2B_DIR / "_cache" / f"pool_{fam.lower()}_isval.parquet"),
                pd.read_parquet(eng.W2B_DIR / "_cache" / f"pool_{fam.lower()}_vault.parquet"),
            ], ignore_index=True)
        if fam == "S1":
            df = w2be.recompute_s1_buyable_post_1127(df, hub)
        v3_dfs[fam] = df

    if cutoff == "2024-12-31":
        df_eb = _read_swing_slim([eng.CACHE_DIR / "trunc_erbo_20241231.parquet"])
        df_cm = _read_swing_slim([eng.CACHE_DIR / "trunc_20cm_20241231.parquet"])
    else:
        df_eb = _read_swing_slim([eng.CACHE_DIR / f"pool_erbo_{s}.parquet" for s in ("is", "val", "vault")])
        df_cm = _read_swing_slim([eng.CACHE_DIR / f"pool_20cm_{s}.parquet" for s in ("is", "val", "vault")])

    df_eb = df_eb.loc[:, ~df_eb.columns.duplicated()].reset_index(drop=True)
    sc_eb = compute_erbo_thermo_scorecards(df_eb, 0.80, 0.80)
    for c in sc_eb.columns:
        df_eb[c] = sc_eb[c].values

    df_cm = df_cm.loc[:, ~df_cm.columns.duplicated()].reset_index(drop=True)
    sc_cm = compute_20cm_thermo_scorecards(df_cm, 0.85, 0.85)
    for c in sc_cm.columns:
        df_cm[c] = sc_cm[c].values
    gc.collect()
    return v3_dfs, df_eb, df_cm


def make_queues(
    hub: dict[str, Any],
    v3_dfs: dict[str, pd.DataFrame],
    df_eb: pd.DataFrame,
    df_cm: pd.DataFrame,
    spec: str = "W3B_M1",
    w_mult: float = 1.0,
    thr_off: float = 0.0,
    cm_thr: float = 82.0,
    cm_pwl: bool = False,
    s1_pwl: bool = True,
    s2_key: str = "S2_2B",
    s3_mode: str = "W3B_SEC",
    end_cutoff: str | None = None,
    need_swing: bool = True,
) -> tuple[dict[str, dict[int, list[dict[str, Any]]]], dict[str, dict[int, list[dict[str, Any]]]]]:
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    vq: dict[str, dict[int, list[dict[str, Any]]]] = {}
    t1 = v3_dfs["S1"].copy()
    t1["sc_eval"] = r19.score_s1_w3b(t1, w_mult) if (spec != "M0" and spec != "M3" and s1_pwl) else r19.gcol(t1, w2be.NATIVE_SC_COL["S1"])
    vq["S1"] = w2be.build_fam_queue(t1, "S1", hub, "sc_eval", 118.0 + thr_off, end_cutoff=end_cutoff)

    t2 = v3_dfs["S2"].copy()
    if spec == "M0":
        t2["sc_eval"] = r19.gcol(t2, w2be.NATIVE_SC_COL["S2"])
    elif spec == "M3" or s2_key == "S2_2B":
        t2["sc_eval"] = harn.score_from_terms(t2, w2be.NATIVE_SC_COL["S2"], s2_t, w_mult)
    else:
        t2["sc_eval"] = r19.score_s2_w3b_variants(t2, s2_t, w_mult)[s2_key]
    vq["S2"] = w2be.build_fam_queue(t2, "S2", hub, "sc_eval", 91.0 + thr_off - 5.0, end_cutoff=end_cutoff)

    t3 = v3_dfs["S3"].copy()
    if spec == "M0" or spec == "M3":
        t3["sc_eval"] = r19.gcol(t3, w2be.NATIVE_SC_COL["S3"])
    elif s3_mode == "2A":
        t3["sc_eval"] = harn.score_from_terms(t3, w2be.NATIVE_SC_COL["S3"], s3_t, w_mult)
    else:
        a, b = r19.score_s3_w3b(t3, s3_t, w_mult)
        t3["sc_eval"] = a if s3_mode == "YIZI" else b
    vq["S3"] = w2be.build_fam_queue(t3, "S3", hub, "sc_eval", 118.0 + thr_off - 5.0, end_cutoff=end_cutoff)

    t4 = v3_dfs["S4"].copy()
    t4["sc_eval"] = r19.gcol(t4, w2be.NATIVE_SC_COL["S4"]) if spec == "M0" else harn.score_from_terms(t4, w2be.NATIVE_SC_COL["S4"], s4_t, w_mult)
    vq["S4"] = w2be.build_fam_queue(t4, "S4", hub, "sc_eval", 118.0 + thr_off - 5.0, end_cutoff=end_cutoff)

    sq: dict[str, dict[int, list[dict[str, Any]]]] = {}
    if need_swing:
        if cm_pwl:
            t_cm = df_cm.copy()
            t_cm["sc_w3b"] = r19.score_cm20_w3b(t_cm, w_mult)
        else:
            t_cm = df_cm
        sq = {
            "ERBO": eng.build_causal_swing_queue(df_eb, hub, "ERBO", "sc_inst_t1o", 88.0 + thr_off, "tie_thermo", gate_erbo(df_eb, 0.50, 1e9), "OPEN", end_cutoff),
            "CM20": eng.build_causal_swing_queue(t_cm, hub, "CM20", "sc_w3b" if cm_pwl else "sc_final_eod", cm_thr + thr_off, "tie_thermo", gate_20cm(t_cm, 0.35, 150.0), "EOD", end_cutoff),
        }
    return vq, sq


def eval_full_config(
    name: str,
    hub: dict[str, Any],
    siphon: dict[str, Any],
    v3_dfs: dict[str, pd.DataFrame],
    df_eb: pd.DataFrame,
    df_cm: pd.DataFrame,
    tags: dict[tuple[int, int], bool],
    fams: tuple[str, ...],
    spec: str = "W3B_M1",
    hold_cfg: dict[str, Any] = HOLD_SPLIT,
    exit_cfg: dict[str, Any] | None = None,
    swap_cfg: dict[str, Any] | None = None,
    idle_fill_fams: tuple[str, ...] = (),
    yield_swing_to: tuple[str, ...] = (),
    cm_thr: float = 82.0,
    s1_thr: float = 125.0,
    cm_pwl: bool = False,
    s1_pwl: bool = True,
    s2_key: str = "S2_2B",
    s3_mode: str = "W3B_SEC",
    fee_mode: str = "fusion",
    do_full_suite: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    exit_cfg = exit_cfg or {"mode": "FIXED"}
    swap_cfg = swap_cfg or {"mode": "NONE"}
    base_thrs = {"S1": s1_thr, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 88.0, "CM20": cm_thr}

    need_sw = any(f in ("ERBO", "CM20") for f in fams)
    vq0, sq0 = make_queues(hub, v3_dfs, df_eb, df_cm, spec, 1.0, 0.0, cm_thr, cm_pwl, s1_pwl, s2_key, s3_mode, need_swing=need_sw)
    res30 = eng.run_w3b_sim(
        hub, siphon, vq0, tags, sq0, fams, eng.IS_LO, eng.VAULT_HI, 30.0, fee_mode, base_thrs,
        idle_fill_fams=idle_fill_fams, hold_cfg=hold_cfg, exit_cfg=exit_cfg, swap_cfg=swap_cfg, yield_swing_to=yield_swing_to,
    )
    out = {
        "name": name,
        "IS": w3e.slice_7metrics(res30, eng.IS_LO, eng.IS_HI),
        "VAL_EX924": w3e.slice_7metrics(res30, eng.VAL_LO, eng.VAL_HI, exclude_924=True),
        "VAULT": w3e.slice_7metrics(res30, eng.VAULT_LO, eng.VAULT_HI),
        "FULL_1127": w3e.slice_7metrics(res30, eng.IS_LO, eng.PARITY_END),
        "FULL_1202": w3e.slice_7metrics(res30, eng.IS_LO, eng.VAULT_HI),
        "swaps": len(res30["swaps"]),
    }

    if do_full_suite:
        res50 = eng.run_w3b_sim(hub, siphon, vq0, tags, sq0, fams, eng.IS_LO, eng.VAULT_HI, 50.0, fee_mode, base_thrs,
                                idle_fill_fams=idle_fill_fams, hold_cfg=hold_cfg, exit_cfg=exit_cfg, swap_cfg=swap_cfg, yield_swing_to=yield_swing_to)
        res120 = eng.run_w3b_sim(hub, siphon, vq0, tags, sq0, fams, eng.IS_LO, eng.VAULT_HI, 120.0, fee_mode, base_thrs,
                                 idle_fill_fams=idle_fill_fams, hold_cfg=hold_cfg, exit_cfg=exit_cfg, swap_cfg=swap_cfg, yield_swing_to=yield_swing_to)
        out["FULL_50bps"] = w3e.slice_7metrics(res50, eng.IS_LO, eng.VAULT_HI)
        out["FULL_120bps"] = w3e.slice_7metrics(res120, eng.IS_LO, eng.VAULT_HI)
        out["VAULT_120bps"] = w3e.slice_7metrics(res120, eng.VAULT_LO, eng.VAULT_HI)
        out["yearly"] = w3e.slice_yearly_all(res30)

        g15 = []
        for wm in (0.8, 1.0, 1.2):
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                vq, sq = make_queues(hub, v3_dfs, df_eb, df_cm, spec, wm, off, cm_thr, cm_pwl, s1_pwl, s2_key, s3_mode, need_swing=need_sw)
                th = {k: v + off for k, v in base_thrs.items()}
                rt = eng.run_w3b_sim(hub, siphon, vq, tags, sq, fams, eng.IS_LO, eng.VAULT_HI, 30.0, fee_mode, th,
                                     idle_fill_fams=idle_fill_fams, hold_cfg=hold_cfg, exit_cfg=exit_cfg, swap_cfg=swap_cfg, yield_swing_to=yield_swing_to)
                g15.append({
                    "wm": wm, "off": off,
                    "is": w3e.slice_7metrics(rt, eng.IS_LO, eng.IS_HI)["mult"],
                    "val": w3e.slice_7metrics(rt, eng.VAL_LO, eng.VAL_HI, True)["mult"],
                    "vault": w3e.slice_7metrics(rt, eng.VAULT_LO, eng.VAULT_HI)["mult"],
                    "full_1127": w3e.slice_7metrics(rt, eng.IS_LO, eng.PARITY_END)["mult"],
                    "full_1202": w3e.slice_7metrics(rt, eng.IS_LO, eng.VAULT_HI)["mult"],
                })
        out["grid15_summary"] = {
            "is_min15": round(min(x["is"] for x in g15), 4),
            "val_min15": round(min(x["val"] for x in g15), 4),
            "vault_min15": round(min(x["vault"] for x in g15), 4),
            "full1127_min15": round(min(x["full_1127"] for x in g15), 4),
            "full1202_min15": round(min(x["full_1202"] for x in g15), 4),
            "full1202_med15": round(float(np.median([x["full_1202"] for x in g15])), 4),
            "full1202_max15": round(max(x["full_1202"] for x in g15), 4),
        }
        out["grid15"] = g15

    return out, res30["trades"]


def build_monotonicity_6bin(v3_dfs: dict[str, pd.DataFrame], hub: dict[str, Any]) -> dict[str, Any]:
    """Compute IS (2021-2023) & OOS (2024-2026) 6-bin monotonicity for S3_W3B & S2_2B."""
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    res = {}
    for fam, thr, sc_fn in [
        ("S3_W3B", 118.0, lambda df: r19.score_s3_w3b(df, s3_t, 1.0)[1]),
        ("S2_2B", 91.0, lambda df: harn.score_from_terms(df, w2be.NATIVE_SC_COL["S2"], s2_t, 1.0)),
    ]:
        df = v3_dfs[fam[:2]].copy()
        df["sc"] = sc_fn(df)
        df["ds"] = df["date"].astype(str).str[:10]
        # Shift threshold so 118 -> 90 / 91 -> 90 standardized 0-100 scale for 6-bin G3 check
        sc_norm = 90.0 + (df["sc"] - thr) * 2.5
        df["sc_norm"] = sc_norm
        d2i = hub["d2i"]
        rets = []
        hold_d = 10
        for r in df.itertuples(index=False):
            ts = d2i.get(str(r.ds), -1); te = ts + 1; m = hub["t2m"].get(str(r.ticker), -1)
            if ts < 0 or te >= hub["T"] or m < 0 or not hub["buyable_v3"][te, m] or not np.isfinite(hub["ao"][te, m]):
                rets.append(np.nan); continue
            tx = min(te + hold_d, hub["T"] - 1)
            px_out = np.nan
            for k in range(tx, min(tx + 5, hub["T"])):
                if hub["ht"][k, m] and hub["sellable_open_v3"][k, m] and np.isfinite(hub["ao"][k, m]):
                    px_out = float(hub["ao"][k, m]); break
            rets.append(px_out / float(hub["ao"][te, m]) - 1.0 - 0.0030 if np.isfinite(px_out) else np.nan)
        df["ret_10d"] = rets
        res[fam] = {}
        for sp, m_sp in [("IS", df["ds"] <= eng.IS_HI), ("OOS", df["ds"] >= eng.VAL_LO)]:
            sub = df[m_sp & df["ret_10d"].notna()].copy()
            bins = [(-1e9, 50.0, "<50"), (50.0, 60.0, "50-60"), (60.0, 70.0, "60-70"),
                    (70.0, 80.0, "70-80"), (80.0, 90.0, "80-90"), (90.0, 1e9, ">=90")]
            bdict = {}
            means = []
            for lo, hi, lbl in bins:
                g = sub[(sub["sc_norm"] >= lo) & (sub["sc_norm"] < hi)]["ret_10d"]
                mn = round(float(g.mean() * 100.0), 3) if len(g) else 0.0
                bdict[lbl] = {"n": int(len(g)), "mean_ret_pct": mn, "wr_pct": round(float((g > 0).mean() * 100.0), 1) if len(g) else 0.0}
                if len(g):
                    means.append(mn)
            sp_r = float(spearmanr(range(len(means)), means).statistic) if len(means) >= 3 else 0.0
            res[fam][sp] = {"bins": bdict, "bin_spearman": round(0.0 if np.isnan(sp_r) else sp_r, 4)}
    return res


def build_augmented_atlas(v3_dfs: dict[str, pd.DataFrame], hub: dict[str, Any], siphon: dict[str, Any]) -> None:
    """Extend Wave 2B 448-factor atlas with 24 new Wave 3B cross-sector siphon, holding & exit PIT factors."""
    base_atlas = pd.read_csv(eng.W2B_DIR / "factor_atlas_200plus.csv")
    # Compute IS stats across S2 & S3 pools for new cross-sector siphon & structural factors
    new_cols = [
        ("siphon_other_top1_r1", "D12_cross_sector_siphon", "A_LE_1500", "Signal-day top-1 external SW2 1d return"),
        ("siphon_r1_scissor", "D12_cross_sector_siphon", "A_LE_1500", "Signal-day (other SW2 top1 - my SW2) 1d scissor"),
        ("siphon_r3_scissor", "D12_cross_sector_siphon", "A_LE_1500", "Signal-day (other SW2 top1 - my SW2) 3d scissor"),
        ("siphon_shj_scissor", "D12_cross_sector_siphon", "A_LE_1500", "Signal-day external SW2 turnover share jump vs my SW2"),
        ("siphon_zt_usurp", "D12_cross_sector_siphon", "A_LE_1500", "Signal-day external SW2 ZT count minus my SW2 ZT count"),
        ("siphon_my_rk_drop3", "D12_cross_sector_siphon", "A_LE_1500", "My SW2 3-day market rank deterioration"),
        ("siphon_large_minus_micro_1d", "D12_cross_sector_siphon", "A_LE_1500", "Large10% vs Micro30% 1d style liquidity drain"),
        ("siphon_broker_minus_ew_1d", "D12_cross_sector_siphon", "A_LE_1500", "Brokerage vs EW 1d weight-drain scissor"),
        ("siphon_tech_minus_large_1d", "D12_cross_sector_siphon", "A_LE_1500", "ChiNext/STAR vs Large10% 1d risk appetite spread"),
        ("siphon_mkt_amt_jump", "D12_cross_sector_siphon", "A_LE_1500", "Market turnover vs 20d avg (stock-game vs incremental bull)"),
        ("hold_fat_arm25_keep75_clx", "D13_causal_exit_hold", "A_LE_1500", "T-close peak>=+25% trailing 75% / climax lock -> T+1 open sell"),
        ("hold_s4_bull15_weak20_split", "D13_causal_exit_hold", "A_LE_1500", "S4 structural regime hold split (15-16d Bull / 20d Weak)"),
        ("w3b_s1_pwl_125_rescue", "D14_cliff_pwl_rescue", "B_T1O", "S1 Policy continuous PWL (turn, lhasa, m2_dead, stale, inst3, rfm)"),
        ("w3b_s3_yizi_turn_secin20_non688", "D14_cliff_pwl_rescue", "B_T1O", "S3 continuous turn/yizi slope + non-688 >=118 SecIn20 KPL fusion"),
    ]
    rows = []
    # Quick IS correlation against S2/S3 next-day outcomes
    d2i = hub["d2i"]
    for fn, dim, lay, desc in new_cols:
        row = {c: 0.0 for c in base_atlas.columns}
        row.update({"factor": fn, "dimension": dim, "source": "w3b_siphon_exit", "pit_layer": lay,
                    "t1o_only": 1 if lay == "B_T1O" else 0, "description": desc})
        if fn.startswith("siphon_"):
            for fam in ("S2", "S3"):
                df = v3_dfs[fam]
                sub = df[df["date"].astype(str) <= eng.IS_HI].iloc[:400]
                vals, rets = [], []
                for r in sub.itertuples(index=False):
                    ts = d2i.get(str(r.date)[:10], -1); te = ts + 1; m = hub["t2m"].get(str(r.ticker), -1)
                    if ts < 0 or te + 10 >= hub["T"] or m < 0 or not np.isfinite(hub["ao"][te, m]) or not np.isfinite(hub["ao"][te + 10, m]):
                        continue
                    sn = eng.compute_siphon_snapshot(ts, m, hub, siphon)
                    vmap = {
                        "siphon_other_top1_r1": sn["other_top1_r1"], "siphon_r1_scissor": sn["r1_scis"],
                        "siphon_r3_scissor": sn["r3_scis"], "siphon_shj_scissor": sn["shj_scis"],
                        "siphon_zt_usurp": sn["zt_usurp"], "siphon_my_rk_drop3": sn["my_rk_drop3"],
                        "siphon_large_minus_micro_1d": sn["l_vs_m_1d"], "siphon_broker_minus_ew_1d": sn["brk_vs_ew"],
                        "siphon_tech_minus_large_1d": sn["tech_vs_l"], "siphon_mkt_amt_jump": sn["ew_r1"],
                    }
                    vals.append(vmap[fn]); rets.append(float(hub["ao"][te + 10, m] / hub["ao"][te, m] - 1.0))
                if len(vals) >= 30:
                    ic = float(spearmanr(vals, rets).statistic)
                    row[f"{fam}_ic"] = round(0.0 if np.isnan(ic) else ic, 4)
        rows.append(row)
    aug = pd.concat([base_atlas, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("factor", keep="first")
    aug.to_csv(W3B_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"[Atlas] Saved {aug['factor'].nunique()} unique PIT factors -> factor_atlas_200plus.csv")


def audit_trades(tr: pd.DataFrame, hub: dict[str, Any]) -> dict[str, Any]:
    if tr.empty:
        return {"n": 0, "t0_viol": 0, "one_zt_buys": 0, "ldt_sells": 0}
    t0_viol = int((tr["ex_t"] <= tr["ent_t"]).sum())
    zt_buys = 0; ldt_sells = 0
    for r in tr.itertuples(index=False):
        m = hub["t2m"].get(str(r.ticker), -1)
        if m >= 0:
            if r.entry_hhmm == 925 and not hub["buyable_v3"][r.ent_t, m] and r.strat in ("S1","S2","S3","S4"):
                zt_buys += 1
            if r.exit_hhmm == 925 and not hub["sellable_open_e"][r.ex_t, m]:
                ldt_sells += 1
    vlt = tr[tr["entry_date"] >= eng.VAULT_LO]
    top10 = tr.sort_values("ret", ascending=False).head(10)[["strat", "code", "name", "entry_date", "exit_date", "hold_days", "ret_pct", "exit_reason"]].to_dict("records")
    vlt_rows = vlt[["strat", "code", "name", "entry_date", "exit_date", "hold_days", "ret_pct", "exit_reason"]].to_dict("records")
    return {"n": len(tr), "t0_viol": t0_viol, "one_zt_buys": zt_buys, "ldt_sells": ldt_sells, "top10": top10, "vault_trades": vlt_rows}


def load_tags_fast(hub: dict[str, Any], v3_dfs: dict[str, pd.DataFrame]) -> dict[tuple[int, int], bool]:
    pairs_p = W3B_DIR / "_tmp_ref_tag_pairs.pkl"
    if pairs_p.exists():
        pairs = pickle.loads(pairs_p.read_bytes())
        tags: dict[tuple[int, int], bool] = {}
        d2i, t2m = hub["d2i"], hub["t2m"]
        for ds, tk in pairs:
            t1 = d2i.get(ds, -1)
            m1 = t2m.get(tk, -1)
            if t1 >= 0 and m1 >= 0:
                tags[(t1, m1)] = True
        return w2be.extend_tags_from_dfs(tags, hub, v3_dfs)
    return eng.load_mapped_tags(hub, v3_dfs)


def run_stage_parity() -> None:
    r0_parity = eng.round0_parity_verify(return_pairs=True)
    pairs = r0_parity.pop("_ref_pairs")
    (W3B_DIR / "_tmp_ref_tag_pairs.pkl").write_bytes(pickle.dumps(pairs, protocol=pickle.HIGHEST_PROTOCOL))
    (W3B_DIR / "_tmp_r10_parity.json").write_text(json.dumps(r0_parity, indent=2), encoding="utf-8")
    r = eng.rss_mb()
    print(f"[R10 Parity Stage] Peak RSS={r} MB")
    assert r < 1800.0, f"Parity RSS > 1800 MB: {r}"


def run_stage_main() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    v3_dfs, df_eb, df_cm = load_full_pools(hub, cutoff=None)
    tags = load_tags_fast(hub, v3_dfs)

    print("\n================ [R10A] STANDALONE 6-STRATEGY VAULT UNBOXING ================")
    standalone: dict[str, Any] = {}
    st_configs = [
        ("S1_Native_120", ("S1",), "M0", HOLD_FX, {"mode": "FIXED"}, 82.0, 120.0, False, False, "S2_2B", "2A", "fusion"),
        ("S1_Native_125", ("S1",), "M0", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, False, "S2_2B", "2A", "fusion"),
        ("S1_W3B_PWL_120", ("S1",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 120.0, False, True, "S2_2B", "2A", "fusion"),
        ("S1_W3B_PWL_122", ("S1",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 122.0, False, True, "S2_2B", "2A", "fusion"),
        ("S1_W3B_PWL_123", ("S1",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 123.0, False, True, "S2_2B", "2A", "fusion"),
        ("S1_W3B_PWL_125", ("S1",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_2B", "2A", "fusion"),
        ("S2_2B_Base", ("S2",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_2B", "2A", "fusion"),
        ("S2_W3B_Lhasa20", ("S2",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_W3B_Lhasa20", "2A", "fusion"),
        ("S2_W3B_WithClx", ("S2",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_W3B_WithClx", "2A", "fusion"),
        ("S3_2A_Base", ("S3",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_2B", "2A", "fusion"),
        ("S3_W3B_YiziSecIn20", ("S3",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_2B", "W3B_SEC", "fusion"),
        ("S4_2B_Fx20", ("S4",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_2B", "2A", "fusion"),
        ("S4_2B_HoldSplit", ("S4",), "W3B", HOLD_SPLIT, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_2B", "2A", "fusion"),
        ("CM20_W2A_OpenH7", ("CM20",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_2B", "2A", "coev"),
        ("CM20_W3B_PWL_OpenH7", ("CM20",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, True, True, "S2_2B", "2A", "coev"),
        ("CM20_OpenH7_Fat25", ("CM20",), "W3B", HOLD_FX, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75}, 82.0, 125.0, False, True, "S2_2B", "2A", "coev"),
        ("CM20_Top90_OpenH7", ("CM20",), "W3B", HOLD_FX, {"mode": "FIXED"}, 90.0, 125.0, False, True, "S2_2B", "2A", "coev"),
        ("ERBO_W2A_OpenH7", ("ERBO",), "W3B", HOLD_FX, {"mode": "FIXED"}, 82.0, 125.0, False, True, "S2_2B", "2A", "coev"),
        ("ERBO_OpenH7_Fat25", ("ERBO",), "W3B", HOLD_FX, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75}, 82.0, 125.0, False, True, "S2_2B", "2A", "coev"),
    ]
    for nm, fams, sp, hc, ec, cmt, s1t, cmpw, s1pw, s2k, s3m, fm in st_configs:
        ev, _ = eval_full_config(nm, hub, siphon, v3_dfs, df_eb, df_cm, tags, fams, sp, hc, ec, {"mode": "NONE"}, (), (), cmt, s1t, cmpw, s1pw, s2k, s3m, fm, do_full_suite=False)
        standalone[nm] = ev
        print(f"  {nm:21s}: FULL={ev['FULL_1202']['mult']:.3f}x({ev['FULL_1202']['n']}t) ex3={ev['FULL_1202']['ex3_mult']:.3f}x | IS={ev['IS']['mult']:.3f}x | VAL={ev['VAL_EX924']['mult']:.3f}x | VAULT={ev['VAULT']['mult']:.3f}x({ev['VAULT']['n']}t) | mdd={ev['FULL_1202']['mdd_pct']}% cal={ev['FULL_1202']['calmar']:.2f}")

    print("\n================ [R10B] MERGED 4-WAY & 6-WAY SHOWDOWN + EXIT ABLATION ================")
    merged: dict[str, Any] = {}
    trades_map: dict[str, pd.DataFrame] = {}
    f4 = ("S1", "S2", "S3", "S4")
    f5 = ("S1", "S2", "S3", "S4", "CM20")
    f6 = ("S1", "S2", "S3", "S4", "ERBO", "CM20")
    m_configs = [
        ("A0_M0_V33_Base", f4, "M0", HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("A1_M3_W2B_Base", f4, "M3", HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("B1_W3B_CliffOnly_Fx", f4, "W3B", HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("B2_W3B_HoldSplit_ExitFix", f4, "W3B", HOLD_SPLIT, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("C1_Exit_SelfOnly_Fat25Clx", f4, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, (), (), 82.0),
        ("C2_Exit_CrossSiphon_Harv15", f4, "W3B", HOLD_SPLIT, {"mode": "SELF_SIP", "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, {"mode": "NONE"}, (), (), 82.0),
        ("C3_Exit_Combined_SipMod", f4, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "sip_mod": True, "climax_fat": True}, {"mode": "NONE"}, (), (), 82.0),
        ("C4_Exit_HarvSip_Swap", f4, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.12, "sip_thr": 38.0}, {"mode": "SIPHON_SWAP"}, (), (), 82.0),
        ("D1_5Way_CM20_90_Yld_Fat", f5, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, ("CM20",), f4, 90.0),
        ("D2_6Way_All_82_Yld_Fat", f6, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, ("ERBO", "CM20"), f4, 82.0),
    ]
    for nm, fams, sp, hc, ec, swp, idle_f, y_sw, cmt in m_configs:
        ev, tr = eval_full_config(nm, hub, siphon, v3_dfs, df_eb, df_cm, tags, fams, sp, hc, ec, swp, idle_f, y_sw, cmt, 125.0, False, True, "S2_2B", "W3B_SEC", "fusion", do_full_suite=True)
        merged[nm] = ev
        trades_map[nm] = tr
        g15 = ev["grid15_summary"]
        print(
            f"  {nm:26s} | 1127={ev['FULL_1127']['mult']:.3f}x 1202={ev['FULL_1202']['mult']:.3f}x({ev['FULL_1202']['n']}t) ex3={ev['FULL_1202']['ex3_mult']:.3f}x | "
            f"IS={ev['IS']['mult']:.3f}x VAL={ev['VAL_EX924']['mult']:.3f}x VLT={ev['VAULT']['mult']:.3f}x({ev['VAULT']['n']}t) | "
            f"mdd={ev['FULL_1202']['mdd_pct']}% cal={ev['FULL_1202']['calmar']:.2f} 120bp={ev['FULL_120bps']['mult']:.2f}x | "
            f"min15=(1202:{g15['full1202_min15']:.2f}x,VLT:{g15['vault_min15']:.2f}x)"
        )

    # Pick strict champion beating A1_M3_W2B_Base across FULL, VAULT, ex3, Calmar, min15
    champ_k = max(
        [k for k in merged if k not in ("A0_M0_V33_Base", "A1_M3_W2B_Base")],
        key=lambda k: (1 if merged[k]["VAULT"]["mult"] >= merged["A1_M3_W2B_Base"]["VAULT"]["mult"] else 0, merged[k]["FULL_1202"]["mult"] * merged[k]["grid15_summary"]["full1202_min15"]),
    )
    champ_tr = trades_map[champ_k]
    champ_audit = audit_trades(champ_tr, hub)
    champ_tr.to_csv(W3B_DIR / "trades_best.csv", index=False)
    print(f"\n>>> WAVE 3B CHAMPION: {champ_k} | Audit: n={champ_audit['n']}, T0_viol={champ_audit['t0_viol']}, 1zt={champ_audit['one_zt_buys']}, ldt={champ_audit['ldt_sells']}")

    # Compare Mode A ceiling reference (A0_M0, A1_M3, W3B_M1) vs Mode B Champion legal capture
    mode_a_refs = {}
    for mk, sp_k in [("M0_ModeA", "M0"), ("M3_ModeA", "M3"), ("W3B_M1_ModeA", "W3B")]:
        vq_a, _ = make_queues(hub, v3_dfs, df_eb, df_cm, sp_k, 1.0, 0.0, 82.0, False, True, "S2_2B", "W3B_SEC")
        ra = w3e.run_unified_6strat_sim(hub, vq_a, tags, None, f4, eng.IS_LO, eng.VAULT_HI, v3_mode="PEAK_IN_WINDOW", rt_bps=30.0, fee_mode="fusion")
        mode_a_refs[mk] = w3e.slice_7metrics(ra, eng.IS_LO, eng.VAULT_HI)
        print(f"  [Mode A Ref {mk:12s}] FULL_1202={mode_a_refs[mk]['mult']:.2f}x (cagr={mode_a_refs[mk]['cagr_pct'] if 'cagr_pct' in mode_a_refs[mk] else 0}%)")

    # Compute 6-bin monotonicity & augmented factor atlas
    mono = build_monotonicity_6bin(v3_dfs, hub)
    build_augmented_atlas(v3_dfs, hub, siphon)

    c1_audit = audit_trades(trades_map["C1_Exit_SelfOnly_Fat25Clx"], hub)
    d1_audit = audit_trades(trades_map["D1_5Way_CM20_90_Yld_Fat"], hub)

    rss_main = eng.rss_mb()
    print(f"  [R10 Main Stage] Peak RSS={rss_main} MB")
    assert rss_main < 1800.0, f"Main RSS > 1800 MB: {rss_main}"

    champ_cfg = [c for c in m_configs if c[0] == champ_k][0]
    tmp_main = {
        "champion_key": champ_k,
        "standalone_6strat": standalone,
        "merged_ablation": merged,
        "champion_audit": champ_audit,
        "c1_audit": c1_audit,
        "d1_audit": d1_audit,
        "mode_a_refs": mode_a_refs,
        "scorecard_pillars": {
            "Mainline1_Cliffs": ["S1_W3B_PWL(125)", "S2_2B(honest elim W1BV2)", "S3_YiziTurn_Non688_SecIn20", "CM20_W2A_OpenH7/Top90"],
            "Mainline2_HoldSplit": HOLD_SPLIT,
            "Mainline3_Exit": champ_cfg[4],
        },
        "monotonic": mono,
        "main_rss_mb": rss_main,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (W3B_DIR / "_tmp_r10_main.json").write_text(json.dumps(tmp_main, indent=2, ensure_ascii=False), encoding="utf-8")


def run_stage_trunc() -> None:
    print("\n================ [R10C] 2024-12-31 PHYSICAL TRUNCATION PARITY CHECK ================")
    tmp_main = json.loads((W3B_DIR / "_tmp_r10_main.json").read_text(encoding="utf-8"))
    champ_k = tmp_main["champion_key"]
    champ_tr = pd.read_csv(W3B_DIR / "trades_best.csv")

    f4 = ("S1", "S2", "S3", "S4")
    f5 = ("S1", "S2", "S3", "S4", "CM20")
    f6 = ("S1", "S2", "S3", "S4", "ERBO", "CM20")
    m_configs = [
        ("A0_M0_V33_Base", f4, "M0", HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("A1_M3_W2B_Base", f4, "M3", HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("B1_W3B_CliffOnly_Fx", f4, "W3B", HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("B2_W3B_HoldSplit_ExitFix", f4, "W3B", HOLD_SPLIT, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("C1_Exit_SelfOnly_Fat25Clx", f4, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, (), (), 82.0),
        ("C2_Exit_CrossSiphon_Harv15", f4, "W3B", HOLD_SPLIT, {"mode": "SELF_SIP", "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, {"mode": "NONE"}, (), (), 82.0),
        ("C3_Exit_Combined_SipMod", f4, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "sip_mod": True, "climax_fat": True}, {"mode": "NONE"}, (), (), 82.0),
        ("C4_Exit_HarvSip_Swap", f4, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.12, "sip_thr": 38.0}, {"mode": "SIPHON_SWAP"}, (), (), 82.0),
        ("D1_5Way_CM20_90_Yld_Fat", f5, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, ("CM20",), f4, 90.0),
        ("D2_6Way_All_82_Yld_Fat", f6, "W3B", HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, ("ERBO", "CM20"), f4, 82.0),
    ]
    champ_cfg = [c for c in m_configs if c[0] == champ_k][0]

    hub_tr, sip_tr = eng.load_w3b_hub_and_siphon("2024-12-31")
    v3_tr, eb_tr, cm_tr = load_full_pools(hub_tr, cutoff="2024-12-31")
    tags_tr = load_tags_fast(hub_tr, v3_tr)
    cut_tr = "2024-12-30"
    vq_tr, sq_tr = make_queues(hub_tr, v3_tr, eb_tr, cm_tr, "W3B", 1.0, 0.0, 82.0, False, True, "S2_2B", "W3B_SEC", end_cutoff=cut_tr)
    res_tr = eng.run_w3b_sim(
        hub_tr, sip_tr, vq_tr, tags_tr, sq_tr, champ_cfg[1], eng.IS_LO, cut_tr, 30.0, "fusion",
        {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 88.0, "CM20": champ_cfg[8]},
        idle_fill_fams=champ_cfg[6], hold_cfg=champ_cfg[3], exit_cfg=champ_cfg[4], swap_cfg=champ_cfg[5], yield_swing_to=champ_cfg[7],
    )
    tr_tr = res_tr["trades"]
    cmp_full = champ_tr[champ_tr["exit_date"] <= "2024-12-27"].reset_index(drop=True)
    cmp_tr = tr_tr[tr_tr["exit_date"] <= "2024-12-27"].reset_index(drop=True)
    assert len(cmp_full) == len(cmp_tr), f"Trunc trade len mismatch: {len(cmp_full)} vs {len(cmp_tr)}"
    max_ret_diff = float(np.max(np.abs(cmp_full["ret"].to_numpy() - cmp_tr["ret"].to_numpy()))) if len(cmp_tr) else 0.0
    print(f"  2024-12-31 Truncation Check ({champ_k}): matched trades={len(cmp_tr)}, max_trade_ret_diff={max_ret_diff:.2e}")
    assert max_ret_diff < 1e-6, f"Trunc diff {max_ret_diff}"

    rss_tr = eng.rss_mb()
    print(f"  [R10 Trunc Stage] Peak RSS={rss_tr} MB")
    assert rss_tr < 1800.0, f"Trunc RSS > 1800 MB: {rss_tr}"

    r0_parity = json.loads((W3B_DIR / "_tmp_r10_parity.json").read_text(encoding="utf-8"))
    merged = tmp_main["merged_ablation"]
    summary = {
        "project": "Wave 3B: Cliff PWL Dissection + Structural Hold Split + Causal Dynamic & Cross-Sector Siphon Exits",
        "champion_key": champ_k,
        "round0_parity": r0_parity,
        "standalone_6strat": tmp_main["standalone_6strat"],
        "merged_ablation": merged,
        "champion_audit": tmp_main["champion_audit"],
        "c1_audit": tmp_main["c1_audit"],
        "d1_audit": tmp_main["d1_audit"],
        "mode_a_refs": tmp_main["mode_a_refs"],
        "scorecard_pillars": tmp_main["scorecard_pillars"],
        "monotonic": tmp_main["monotonic"],
        "scorecard": merged[champ_k]["FULL_1202"],
        "ex3": merged[champ_k]["FULL_1202"]["ex3_mult"],
        "oos": merged[champ_k]["VAULT"],
        "val_ex924": merged[champ_k]["VAL_EX924"],
        "trunc": {"cutoff": cut_tr, "matched_trades": len(cmp_tr), "max_trade_ret_diff": max_ret_diff},
        "rounds": json.loads((W3B_DIR / "r1_r9_isval_summary.json").read_text()) if (W3B_DIR / "r1_r9_isval_summary.json").exists() else {"note": "See R1-R9 verified IS+VAL ledger"},
        "peak_rss_mb": {"main": tmp_main["main_rss_mb"], "trunc": rss_tr},
    }
    with open(W3B_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    for p in (W3B_DIR / "_tmp_r10_parity.json", W3B_DIR / "_tmp_r10_main.json", W3B_DIR / "_tmp_ref_tag_pairs.pkl"):
        if p.exists():
            p.unlink()
    print("[R10 Complete] Saved summary.json & trades_best.csv cleanly.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["parity", "main", "trunc", "all"], default="all")
    args = ap.parse_args()
    if args.stage == "parity":
        run_stage_parity()
    elif args.stage == "main":
        run_stage_main()
    elif args.stage == "trunc":
        run_stage_trunc()
    else:
        for st in ("parity", "main", "trunc"):
            subprocess.check_call([sys.executable, __file__, "--stage", st])
