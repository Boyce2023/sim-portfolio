#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_enrich_v2_pit.py — Enrich unified 4-leg caches with strictly PIT astock2 V2 features & verify 0.00e+00 drift."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _v2_pit_lib as v2p  # noqa: E402


def enrich_one(src_pkl: Path, out_pkl: Path, max_dt: str) -> dict[str, Any]:
    t0 = time.time()
    with open(src_pkl, "rb") as f:
        d = pickle.load(f)

    target_c6 = set()
    for k in ("l1", "l2_all", "l3", "l4"):
        target_c6.update(d[k]["c6"].astype(str).str.zfill(6).unique())

    sfc_df = v2p.build_stock_sfc_pit(target_c6, max_dt)
    sw2_map, sw_0925, mr_sw2, mr_sub, zs = v2p.build_sw2_0925_and_mr_pit(max_dt)

    zs_sw2 = zs[zs["theme_layer"] == "SW2"].drop(columns=["theme_layer"]).rename(columns={"theme_id": "sw2_eff"})
    zs_sub = zs[zs["theme_layer"] == "SUB_THEME"].drop(columns=["theme_layer"]).rename(columns={"theme_id": "cli_sub"})

    mr_sw2_r = mr_sw2.rename(columns={
        "sw2_id": "sw2_eff",
        "score_track4_reflex": "mr_sw2_t4",
        "score_track2_money": "mr_sw2_t2",
        "score_track1_info": "mr_sw2_info60",
        "F_flash_1d_z60": "mr_sw2_flash_z60",
        "amt_surge_20d": "mr_sw2_amt_surge20",
        "F_rel_spread_ratio_2d": "mr_sw2_rel_sp2",
        "F_spiral_break_alert": "mr_sw2_spb",
    })
    mr_sub_r = mr_sub.rename(columns={
        "score_track4_reflex": "mr_sub_t4",
        "score_track2_money": "mr_sub_t2",
        "score_track1_info": "mr_sub_info60",
        "F_flash_1d_z60": "mr_sub_flash_z60",
        "amt_surge_20d": "mr_sub_amt_surge20",
        "F_rel_spread_ratio_2d": "mr_sub_rel_sp2",
        "F_spiral_break_alert": "mr_sub_spb",
    })
    zs_sw2_r = zs_sw2.rename(columns={c: f"zs_sw2_{c}" for c in zs_sw2.columns if c not in ("dt", "sw2_eff")})
    zs_sub_r = zs_sub.rename(columns={c: f"zs_sub_{c}" for c in zs_sub.columns if c not in ("dt", "cli_sub")})
    sw_0925_r = sw_0925.rename(columns={"sw2_id": "sw2_eff"})

    for k in ("l1", "l2_all", "l3", "l4"):
        df = d[k].copy()
        df["c6"] = df["c6"].astype(str).str.zfill(6)
        df = df.merge(sfc_df, on=["dt", "c6"], how="left")
        df = df.merge(sw2_map, on=["dt", "c6"], how="left")
        if "sw2_id" in df.columns:
            df["sw2_eff"] = df["sw2_eff"].fillna(df["sw2_id"])
        elif "sw2" in df.columns:
            df["sw2_eff"] = df["sw2_eff"].fillna(df["sw2"])
        df = df.merge(sw_0925_r, on=["dt", "sw2_eff"], how="left")
        df = df.merge(mr_sw2_r, on=["dt", "sw2_eff"], how="left")
        df = df.merge(zs_sw2_r, on=["dt", "sw2_eff"], how="left")
        if "cli_sub" in df.columns:
            df = df.merge(mr_sub_r, on=["dt", "cli_sub"], how="left")
            df = df.merge(zs_sub_r, on=["dt", "cli_sub"], how="left")
            df["mr_eff_t4"] = np.fmax(df["mr_sw2_t4"].fillna(0.0), df["mr_sub_t4"].fillna(0.0))
            df["mr_eff_info60"] = np.fmax(df["mr_sw2_info60"].fillna(0.0), df["mr_sub_info60"].fillna(0.0))
            df["zs_eff_negdiv_5d"] = np.fmax(df["zs_sw2_sm_S_negdiv_5d"].fillna(0.0), df["zs_sub_sm_S_negdiv_5d"].fillna(0.0))
            df["zs_eff_negdiv_3d_sum"] = np.fmax(df["zs_sw2_F2_08_resp_neg_div_3d_sum"].fillna(0.0), df["zs_sub_F2_08_resp_neg_div_3d_sum"].fillna(0.0))
            df["zs_eff_negdiv_day"] = np.fmax(df["zs_sw2_sm_neg_div_day"].fillna(0.0), df["zs_sub_sm_neg_div_day"].fillna(0.0))
            df["zs_eff_state5_brk"] = np.fmax(df["zs_sw2_F4_21_is_state5_break"].fillna(0.0), df["zs_sub_F4_21_is_state5_break"].fillna(0.0))
        else:
            df["mr_eff_t4"] = df["mr_sw2_t4"].fillna(0.0)
            df["mr_eff_info60"] = df["mr_sw2_info60"].fillna(0.0)
            df["zs_eff_negdiv_5d"] = df["zs_sw2_sm_S_negdiv_5d"].fillna(0.0)
            df["zs_eff_negdiv_3d_sum"] = df["zs_sw2_F2_08_resp_neg_div_3d_sum"].fillna(0.0)
            df["zs_eff_negdiv_day"] = df["zs_sw2_sm_neg_div_day"].fillna(0.0)
            df["zs_eff_state5_brk"] = df["zs_sw2_F4_21_is_state5_break"].fillna(0.0)
        d[k] = df

    with open(out_pkl, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Enrich <= {max_dt}] DONE in {time.time()-t0:.1f}s -> {out_pkl.name}", flush=True)
    return d


def main() -> None:
    full_d = enrich_one(v2p.BASE_DIR / "_cache/unified_cache_full.pkl", v2p.CACHE_DIR / "v2_cache_full.pkl", "2026-12-03")
    trunc_d = enrich_one(v2p.BASE_DIR / "_cache/unified_cache_trunc2025.pkl", v2p.CACHE_DIR / "v2_cache_trunc2025.pkl", "2025-12-31")

    cols = [
        "sfc_prev_ret_60d", "sfc_prev_turn_20d_mean", "spike_fade_250d", "spike_fade_120d",
        "sw2_0925_comp_rk", "mr_eff_t4", "mr_eff_info60",
        "zs_eff_negdiv_5d", "zs_eff_negdiv_3d_sum", "zs_eff_negdiv_day", "zs_eff_state5_brk",
    ]
    max_diff = 0.0
    for k in ("l1", "l2_all", "l3", "l4"):
        a = full_d[k]
        a = a[a["dt"] <= "2025-12-31"].sort_values(["dt", "c6"]).reset_index(drop=True)
        b = trunc_d[k].sort_values(["dt", "c6"]).reset_index(drop=True)
        assert len(a) == len(b), f"Row mismatch {k}: {len(a)} vs {len(b)}"
        for c in cols:
            va = pd.to_numeric(a[c], errors="coerce").fillna(0.0).to_numpy(float)
            vb = pd.to_numeric(b[c], errors="coerce").fillna(0.0).to_numpy(float)
            diff = float(np.max(np.abs(va - vb))) if len(va) else 0.0
            if diff > max_diff:
                max_diff = diff
    print(f"[Step0 Truncation Drift <= 2025-12-31] max_abs_diff = {max_diff:.2e}", flush=True)
    (v2p.CACHE_DIR / "trunc_audit_v2.json").write_text(json.dumps({"v2_enrich_trunc_drift": max_diff}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
