#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_build_r2_pools.py — Clean End-Cutoff Parameterized Builder for E2 Human Consensus R2 (`Liq08` & `WideR2`)
plus Hard Physical Truncation Verification (`2024-12-31`, `use_cache=False`, `max_abs_diff == 0.0`).
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
R2_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2"
R2_CACHE = R2_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(R2_DIR))

from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers
from _scorecard_500vec import compute_sc_500vec
from _feat_name_consensus import add_name_and_consensus_factors
from _scorecard_human import compute_sc_human, compute_sc_deep_quant
from _exits_and_cooldown_r2 import R2_EXIT_SPECS, simulate_mtm_daily_cd, simulate_r2_exits

# Add sensitivity neighborhood exit specs for Round 2 verification
R2_ALL_EXIT_SPECS = dict(R2_EXIT_SPECS)
R2_ALL_EXIT_SPECS.update({
    "TP15_F8_D7": dict(tp=0.15, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP18_F8_D7": dict(tp=0.18, hard_stop=0.08, use_3dlow=False, stall_day=7, max_hold=11, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP16_F7_D7": dict(tp=0.16, hard_stop=0.07, use_3dlow=False, stall_day=7, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP16_F10_D7": dict(tp=0.16, hard_stop=0.10, use_3dlow=False, stall_day=7, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP16_F8_D8": dict(tp=0.16, hard_stop=0.08, use_3dlow=False, stall_day=8, max_hold=11, zt_mode="ride_pass", arm_h=None, trail_dd=None),
    "TP16_F8_NO_STALL": dict(tp=0.16, hard_stop=0.08, use_3dlow=False, stall_day=0, max_hold=10, zt_mode="ride_pass", arm_h=None, trail_dd=None),
})
R2_EXIT_SPECS.clear()
R2_EXIT_SPECS.update(R2_ALL_EXIT_SPECS)

CORE_R2_RULES = [
    "TP16_D7_3DLOW", "TP16_F8_D7", "TP16_F9_D7", "TP16_F7_D7", "TP16_F10_D7",
    "TP15_F8_D7", "TP18_F8_D7", "TP16_F8_D8", "TP16_F8_NO_STALL",
    "TP20_F8_D7", "ZTU16_NOCAP_F8", "ZTU16_28_F8", "P12_TRAIL_F8", "P14_TRAIL_F9",
]


def build_liq08_r2(
    end_cutoff: str = "2026-12-01",
    use_cache: bool = True,
    hub: dict[str, Any] | None = None,
    rules: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    R2_CACHE.mkdir(parents=True, exist_ok=True)
    tag = end_cutoff.replace("-", "")
    cp = R2_CACHE / f"liq08_full_{tag}.parquet"

    if hub is None:
        hub = load_price_hub(end_cutoff=end_cutoff)
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    rules = rules or CORE_R2_RULES

    if use_cache and cp.exists():
        df = pd.read_parquet(cp)
        nc_cols = [c for c in df.columns if c.startswith("nc_") or c.startswith("ng_") or c.startswith("cs_")]
        if all(f"{r}_ret" in df.columns for r in rules):
            print(f"[Liq08R2 Cache Hit] {len(df)} rows ({df['date'].min()}..{df['date'].max()})")
            return df, hub, nc_cols

    t0 = time.time()
    src = pd.read_parquet(OLD500 / "_cache/modern_candidates_600f.parquet")
    src = src[src["date"] <= end_cutoff].copy().reset_index(drop=True)
    src["ti_hub"] = src["date"].map(d["d2i"]).astype(np.int32)
    src["j_hub"] = src["code"].map(d["c2j"]).astype(np.int32)
    src["buy_ti_hub"] = src["ti_hub"]
    src["days_listed_hub"] = d["days_listed"][src["ti_hub"].to_numpy(), src["j_hub"].to_numpy()]
    src["sc_500vec"], comp500 = compute_sc_500vec(src)
    src["sc_w2"] = comp500["sc_w2"]
    src["sc_vec18"] = comp500["sc_vec18"]

    liq08 = src[
        (src["is_20"] == 0)
        & (src["amt_t_yi"] >= 0.8)
        & (src["days_listed_hub"] >= 180)
        & (src["true_veto_eod"] == 0)
    ].copy().reset_index(drop=True)
    del src

    nc_df, _, pit_nm = add_name_and_consensus_factors(liq08, hub, end_cutoff=end_cutoff)
    nc_cols = list(nc_df.columns)
    extra = {c: nc_df[c].to_numpy() for c in nc_cols}
    extra["pit_name"] = pit_nm.to_numpy()
    liq08 = pd.concat([liq08, pd.DataFrame(extra, index=liq08.index)], axis=1)
    liq08["sc_human"], _ = compute_sc_human(liq08)

    # Simulate exits on sc_human >= 72 (and full pool for TP16_F8_D7 + TP16_D7_3DLOW for 6-bin monotonicity!)
    base_rules = ["TP16_F8_D7", "TP16_D7_3DLOW"]
    extra_rules = [r for r in rules if r not in base_rules]
    liq08 = simulate_r2_exits(sh, liq08, base_rules)
    if extra_rules:
        m_sub = liq08["sc_human"] >= 72.0
        sub_sim = simulate_r2_exits(sh, liq08[m_sub].copy(), extra_rules)
        for r in extra_rules:
            for suf in ("_ex", "_ret", "_rsn"):
                col = f"{r}{suf}"
                arr = np.full(len(liq08), "" if suf == "_rsn" else (-1 if suf == "_ex" else np.nan), dtype=object if suf == "_rsn" else (np.int32 if suf == "_ex" else np.float64))
                arr[m_sub.to_numpy()] = sub_sim[col].to_numpy()
                liq08[col] = arr

    if use_cache:
        liq08.to_parquet(cp, index=False)
    print(f"[Liq08R2 Built] {len(liq08)} rows in {time.time() - t0:.2f}s (cutoff={end_cutoff})")
    return liq08, hub, nc_cols


def build_wide_r2(
    end_cutoff: str = "2026-12-01",
    use_cache: bool = True,
    hub: dict[str, Any] | None = None,
) -> pd.DataFrame:
    cp = R2_CACHE / f"wide_r2_{end_cutoff.replace('-', '')}.parquet"
    if use_cache and cp.exists():
        df_w = pd.read_parquet(cp)
        print(f"[WideR2 Cache Hit] {len(df_w)} rows")
        return df_w

    src_p = R1_DIR / f"_cache/wide_pool_enriched_{end_cutoff.replace('-', '')}.parquet"
    assert src_p.exists(), f"Missing {src_p}"
    if hub is None:
        hub = load_price_hub(end_cutoff=end_cutoff)
    sh = build_sell_helpers(hub["d"], strict_dt_close=True)
    df_w = pd.read_parquet(src_p)
    df_w["sc_deep_quant"], _ = compute_sc_deep_quant(df_w)
    df_w = simulate_r2_exits(sh, df_w, ["TP16_F8_D7", "TP16_F9_D7", "TP16_D7_3DLOW", "ZTU16_NOCAP_F8", "ZTU16_28_F8"])
    if use_cache:
        df_w.to_parquet(cp, index=False)
    print(f"[WideR2 Built] {len(df_w)} rows (cutoff={end_cutoff})")
    return df_w


def verify_20241231_truncation(df_full: pd.DataFrame, hub_full: dict[str, Any], nc_cols: list[str]) -> dict[str, Any]:
    """Hard physical truncation check: rebuild from 2024-12-31 raw arrays (use_cache=False) & assert 0.0 diff."""
    t0 = time.time()
    hub_tr = load_price_hub(end_cutoff="2024-12-31")
    df_tr, _, _ = build_liq08_r2(end_cutoff="2024-12-31", use_cache=False, hub=hub_tr, rules=["TP16_F8_D7", "TP16_D7_3DLOW"])

    f_sub = df_full[df_full["date"] <= "2024-12-31"].copy()
    m = pd.merge(
        df_tr[["date", "code", "sc_human", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_D7_3DLOW_ret"] + nc_cols],
        f_sub[["date", "code", "sc_human", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_D7_3DLOW_ret"] + nc_cols],
        on=["date", "code"],
        suffixes=("_tr", "_fl"),
    )
    assert len(m) == len(df_tr) == len(f_sub), f"Row count mismatch tr={len(df_tr)} full={len(f_sub)} merged={len(m)}"

    feat_diffs = {}
    for col in nc_cols + ["sc_human"]:
        diff = float(np.nanmax(np.abs(m[f"{col}_tr"].to_numpy(float) - m[f"{col}_fl"].to_numpy(float))))
        feat_diffs[col] = diff
    max_feat_diff = max(feat_diffs.values())

    # Settled exit diff strictly < 2024-12-31
    d_tr_dates = np.array(hub_tr["d"]["dates"], dtype=str)
    d_fl_dates = np.array(hub_full["d"]["dates"], dtype=str)
    ex_tr_dt = np.where(m["TP16_F8_D7_ex_tr"] >= 0, d_tr_dates[np.clip(m["TP16_F8_D7_ex_tr"].to_numpy(int), 0, len(d_tr_dates) - 1)], "9999-99-99")
    ex_fl_dt = np.where(m["TP16_F8_D7_ex_fl"] >= 0, d_fl_dates[np.clip(m["TP16_F8_D7_ex_fl"].to_numpy(int), 0, len(d_fl_dates) - 1)], "9999-99-99")
    settled = (ex_tr_dt < "2024-12-31") & (ex_fl_dt < "2024-12-31")
    max_ret_diff = float(np.nanmax(np.abs(m.loc[settled, "TP16_F8_D7_ret_tr"] - m.loc[settled, "TP16_F8_D7_ret_fl"])))

    # Daily S1 MTM equity return diff up to 2024-12-20 (strictly settled horizon prior to truncation boundary)
    g16_fl = (df_full["d8_mkt_ew_ret_5d"] > -0.03) & (df_full["d8_mkt_zhaban_rate_t"] < 0.36)
    g16_tr = (df_tr["d8_mkt_ew_ret_5d"] > -0.03) & (df_tr["d8_mkt_zhaban_rate_t"] < 0.36)
    dr_fl, leg_fl = simulate_mtm_daily_cd(df_full[g16_fl & (df_full["sc_human"] >= 82.0)], hub_full["d"], "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", rt_bps=30.0, cooldown_days=20)
    dr_tr, leg_tr = simulate_mtm_daily_cd(df_tr[g16_tr & (df_tr["sc_human"] >= 82.0)], hub_tr["d"], "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", rt_bps=30.0, cooldown_days=20)
    cal_tr = np.array(hub_tr["d"]["dates"], dtype=str)
    common_m = (cal_tr >= "2020-08-24") & (cal_tr <= "2024-12-16")
    idx_fl = np.array([hub_full["d"]["d2i"][dt] for dt in cal_tr[common_m]], dtype=np.int32)
    idx_tr = np.flatnonzero(common_m)
    max_mtm_diff = float(np.max(np.abs(dr_fl[idx_fl] - dr_tr[idx_tr])))

    res = {
        "cutoff": "2024-12-31",
        "matched_rows": int(len(m)),
        "settled_trades_checked": int(settled.sum()),
        "max_feature_abs_diff": max_feat_diff,
        "max_settled_ret_abs_diff": max_ret_diff,
        "max_s1_mtm_daily_diff_to_20241216": max_mtm_diff,
        "ledger_settled_match": bool(
            (lambda cols: leg_fl[leg_fl["exit_date"] < "2024-12-31"][cols].reset_index(drop=True).equals(
                leg_tr[leg_tr["exit_date"] < "2024-12-31"][cols].reset_index(drop=True)
            ))(["entry_date", "exit_date", "code", "pit_name", "score", "hold_days", "exit_rsn", "gross_ret_pct", "net_ret_pct"])
        ),
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "PASS" if (max_feat_diff == 0.0 and max_ret_diff == 0.0 and max_mtm_diff < 1e-12) else "FAIL",
    }
    print(f"[Truncation Proof R2] {json.dumps(res, ensure_ascii=False)}")
    assert res["status"] == "PASS", f"Truncation failed: {res}"
    return res


def main() -> None:
    hub_full = load_price_hub(end_cutoff="2026-12-01")
    df_full, hub_full, nc_cols = build_liq08_r2(end_cutoff="2026-12-01", use_cache=True, hub=hub_full)
    build_wide_r2(end_cutoff="2026-12-01", use_cache=True, hub=hub_full)
    proof = verify_20241231_truncation(df_full, hub_full, nc_cols)
    with open(R2_CACHE / "truncation_proof_r2.json", "w") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
