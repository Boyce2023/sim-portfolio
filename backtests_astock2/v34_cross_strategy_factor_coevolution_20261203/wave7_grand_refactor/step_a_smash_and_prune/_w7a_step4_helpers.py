#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_step4_helpers.py — Single-shot R10 VAULT, 15-cell, raw-price & 2024-truncation audit helpers."""
from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w7a_common import (
    ANCHORS, CACHE_DIR, IS_HI, IS_LO, STOCK_PQ, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    W3B_DIR, W4B_DIR, W5_DIR, calc_csi300_excess, gcol, pwl, slice_d15_metrics,
)
from _w7a_graft_lib import build_w6b_queue, graft_delta

for _p in (str(W5_DIR), str(W4B_DIR.parent), str(W4B_DIR.parent / "wave2_astock_thermometer/track_erbo_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _coev_engine as ce  # noqa: E402
from _r10_common import eval_d15_suite  # noqa: E402
import w5_sim_engine as sim_e  # noqa: E402
from run_erbo_r1_to_r9 import E2_EXITS  # noqa: E402


def eval_erbo_full_grafts(cal_df: pd.DataFrame) -> list[dict[str, Any]]:
    de_s3 = pd.read_parquet(CACHE_DIR / "s3p_full_erbo.parquet")
    all_c = pq.ParquetFile(W3B_DIR / "_cache/pool_erbo_is.parquet").schema_arrow.names
    f_cols = [c for c in all_c if c.startswith("f_") or c in ("sig_date", "code", "ticker", "pit_name", "best_theme", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open")]
    df_f = pd.concat([
        pd.read_parquet(W3B_DIR / "_cache/pool_erbo_is.parquet", columns=f_cols),
        pd.read_parquet(W3B_DIR / "_cache/pool_erbo_val.parquet", columns=f_cols),
        pd.read_parquet(W3B_DIR / "_cache/pool_erbo_vault.parquet", columns=f_cols),
    ], ignore_index=True)
    df_f = df_f.loc[:, ~df_f.columns.duplicated()]
    df_f = df_f[df_f["sig_date"].astype(str) <= VLT_HI].sort_values(["sig_date", "code"]).reset_index(drop=True)
    assert len(df_f) == len(de_s3)
    miss = [c for c in de_s3.columns if c not in df_f.columns]
    df_f = pd.concat([df_f, de_s3[miss].reset_index(drop=True)], axis=1)
    del de_s3; gc.collect()

    gate = df_f["erbo_gate"].to_numpy(bool)
    base_sc = gcol(df_f, "sc_w4b_erbo_base")
    out_map = {"OPEN_BASE": ce.precompute_exit_outcomes(df_f, "OPEN", E2_EXITS["BASE"])}
    d_pol = (pwl(gcol(df_f, "pol_amp_s1_win15"), [0, 1, 2], [0, 1.4, 2.0])
             + pwl(gcol(df_f, "pol_amp_macro_5d"), [0, 1.5, 4, 8], [0, 0.8, 1.8, 2.4])
             + pwl(gcol(df_f, "pol_amp_tech_match"), [0, 1.5, 4], [0, 0.8, 1.5])
             - pwl(gcol(df_f, "pol_amp_crack_5d"), [0, 1, 2.5], [0, 0.8, 1.8]))
    configs = [
        ("ERBO_Base_Ref", "Baseline", np.zeros(len(df_f)), 89.5),
        ("G8_W6A_Base_into_ERBO", "Cross_Graft", graft_delta(df_f, "w6a_base", scale=0.80), 89.5),
        ("HA_ERBO_PolAmp_Score", "HypA_Policy", np.round(0.80 * d_pol, 1), 89.5),
    ]
    rows = []
    for nm, grp, dlt, thr in configs:
        df_f["_sc"] = np.round(np.clip(base_sc + dlt, 0.0, 100.0), 1)
        res = eval_d15_suite(df_f, out_map, cal_df, "OPEN", "BASE", "_sc", thr, "tie_thermo", gate, cd_stop=3, end_date=VLT_HI)
        m30, m50, m120 = res["metrics"]["30bps"], res["metrics"]["50bps"], res["metrics"]["120bps"]
        rows.append({
            "exp_id": nm, "group": grp, "base": "E2_ERBO", "thr": str(thr),
            "is_mult": m30["IS"]["mult"], "is_n": m30["IS"]["n"], "is_wr": m30["IS"]["wr_pct"],
            "val_ex924": m30["VAL_EX924"]["mult"], "val_n": m30["VAL_EX924"]["n"], "val_wr": m30["VAL_EX924"]["wr_pct"],
            "vault_cont": m30["VAULT"]["mult"], "vault_n": m30["VAULT"]["n"], "vault_ex3": m30["VAULT"]["ex3_mult"],
            "y2026": m30["Y2026"]["mult"], "full_mult": m30["FULL_21_26"]["mult"], "full_n": m30["FULL_21_26"]["n"],
            "full_ex3": m30["FULL_21_26"]["ex3_mult"], "full_mdd": m30["FULL_21_26"]["mdd_pct"],
            "full_calmar": m30["FULL_21_26"]["calmar"], "full_wr": m30["FULL_21_26"]["wr_pct"],
            "mult_50bps": m50["FULL_21_26"]["mult"], "mult_120bps": m120["FULL_21_26"]["mult"],
            "csi300_ex": round(float(m30["FULL_21_26"].get("excess_csi300_pct", 0.0)), 2),
        })
    del df_f, out_map; gc.collect()
    return rows


def run_full_case(
    exp_id: str, group: str, base_lbl: str,
    hub: dict[str, Any], siphon: dict[str, Any], tags: dict[tuple[int, int], bool],
    dfs: dict[str, pd.DataFrame], sc_map: dict[str, np.ndarray],
    active_fams: tuple[str, ...], thrs: dict[str, float],
    holds: dict[str, int], prio: tuple[str, ...],
    idle_fams: tuple[str, ...] = (), per_sig_hold: dict[tuple[str, int, int], int] | None = None,
    run_anchors: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any], dict[str, Any]]:
    q_v3 = {}
    for f in ("S1", "S2", "S3", "S4"):
        if f in active_fams:
            df_t = dfs[f.lower()].assign(sc_run=sc_map[f.lower()])
            q_v3[f] = sim_e.build_fam_queue_w5(df_t, f, hub, "sc_run", thrs[f], end_cutoff=VLT_HI)
    sq = {"W6B": build_w6b_queue(dfs["w6b"], hub, sc_map["w6b"], min_thr=min(54.0, thrs.get("W6B", 59.0)))} if "W6B" in active_fams else None
    hc = {"mode": "FIXED", "holds": holds}
    ec = {"mode": "FIXED", "per_sig_hold": per_sig_hold or {}}

    r30 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq, active_fams, IS_LO, VLT_HI, 30.0, "fusion", thrs, hc, ec, None, prio_order=prio, idle_fill_fams=idle_fams)
    r50 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq, active_fams, IS_LO, VLT_HI, 50.0, "fusion", thrs, hc, ec, None, prio_order=prio, idle_fill_fams=idle_fams)
    r120 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq, active_fams, IS_LO, VLT_HI, 120.0, "fusion", thrs, hc, ec, None, prio_order=prio, idle_fill_fams=idle_fams)

    mf = slice_d15_metrics(r30, IS_LO, VLT_HI)
    mi = slice_d15_metrics(r30, IS_LO, IS_HI)
    mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
    mvlt = slice_d15_metrics(r30, VLT_LO, VLT_HI)
    my26 = slice_d15_metrics(r30, "2026-01-01", VLT_HI)
    m50 = slice_d15_metrics(r50, IS_LO, VLT_HI)
    m120 = slice_d15_metrics(r120, IS_LO, VLT_HI)

    anc = {}
    if run_anchors:
        for ad in ANCHORS:
            ra = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq, active_fams, ad, VLT_HI, 30.0, "fusion", thrs, hc, ec, None, prio_order=prio, idle_fill_fams=idle_fams)
            anc[ad] = slice_d15_metrics(ra, ad, VLT_HI)

    row = {
        "exp_id": exp_id, "group": group, "base": base_lbl, "thr": str(thrs),
        "is_mult": mi["mult"], "is_n": mi["n"], "is_wr": mi["wr_pct"],
        "val_ex924": mv["mult"], "val_n": mv["n"], "val_wr": mv["wr_pct"],
        "vault_cont": mvlt["mult"], "vault_n": mvlt["n"], "vault_ex3": mvlt["ex3_mult"],
        "y2026": my26["mult"], "full_mult": mf["mult"], "full_n": mf["n"],
        "full_ex3": mf["ex3_mult"], "full_mdd": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_wr": mf["wr_pct"],
        "mult_50bps": m50["mult"], "mult_120bps": m120["mult"], "csi300_ex": mf["csi300_excess_pct"],
    }
    return row, r30["trades"], anc, r30


def audit_vault_raw_prices(trades_df: pd.DataFrame) -> dict[str, Any]:
    if trades_df.empty:
        return {"n_vault_trades": 0, "max_rel_err": 0.0, "pass": True}
    vt = trades_df[trades_df["entry_date"].astype(str) >= VLT_LO].copy()
    if vt.empty:
        return {"n_vault_trades": 0, "max_rel_err": 0.0, "pass": True}
    dts = set(vt["entry_date"].astype(str)) | set(vt["exit_date"].astype(str))
    cds = set(vt["code"].astype(str).str.zfill(6))
    pf = pq.ParquetFile(STOCK_PQ)
    px_map: dict[tuple[str, str], tuple[float, float]] = {}
    for b in pf.iter_batches(batch_size=300_000, columns=["date", "code6", "open", "adj_close", "qfq_factor"]):
        df = b.to_pandas()
        m = df["date"].astype(str).isin(dts) & df["code6"].astype(str).isin(cds)
        for r in df.loc[m].itertuples(index=False):
            q = float(r.qfq_factor) if float(r.qfq_factor) > 0 else 1.0
            px_map[(str(r.date), str(r.code6).zfill(6))] = (float(r.open) / q, float(r.adj_close))
    mx_err = 0.0
    for r in vt.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        ex_hh = int(getattr(r, "exit_hhmm", 925))
        for is_ex, d, px in [(False, str(r.entry_date), float(r.entry_adj_px)), (True, str(r.exit_date), float(r.exit_adj_px))]:
            pair = px_map.get((d, c6))
            if pair:
                ref = pair[1] if (is_ex and ex_hh == 1500) else pair[0]
                if ref and ref > 0:
                    mx_err = max(mx_err, abs(px - ref) / ref)
    return {"n_vault_trades": int(len(vt)), "max_rel_err": round(mx_err, 9), "pass": mx_err <= 1e-5}
