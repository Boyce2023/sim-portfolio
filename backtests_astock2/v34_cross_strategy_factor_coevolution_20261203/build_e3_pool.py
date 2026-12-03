#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_e3_pool.py — Build Pure Zero-Financial PIT Pool for 「20cm 补涨」 (E3_CoEv).
Modern window strictly 2021-01-01 .. 2026-12-02. Physical lockbox split IS+VAL vs VAULT.
Zero yfinance (D12), zero financials/valuations/preann/fund holdings.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

LIB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB_DIR))

from _zflib_core import assert_zero_fin_compliance, roll_mean, roll_sum, rss_mb  # noqa: E402
from shared_zero_fin_factor_lib import build_shared_env, is_tox_reg_blocked  # noqa: E402
from _pool_utils import (  # noqa: E402
    attach_causal_fwd_paths, compute_is_factor_atlas, enrich_chunked,
    export_market_calendar, save_split_lockbox,
)

TRACK_DIR = LIB_DIR / "track_e3_coev"


def build_raw_e3_candidates(env: dict) -> pd.DataFrame:
    hub, alt = env["hub"], env["alt"]
    T, N = hub["T"], hub["N"]
    dates, codes, tickers = hub["dates"], hub["codes"], hub["tickers"]
    ht, is_st, is_20 = hub["ht"], hub["is_st"], hub["is_20_mat"]
    ac, ao, ah, al, vol, amt = hub["ac_ff"], hub["ao"], hub["ah_u"], hub["al_u"], hub["vol"], hub["amt"]
    ret1, fmv, dl, is_zt, is_ldt = hub["ret1"], hub["float_mv"], hub["days_listed"], hub["is_zt"], hub["is_locked_dt"]

    is_20_j = np.flatnonzero((hub["board_id"] == 2) | (hub["board_id"] == 3))
    print(f"[E3 Raw] Scanning {len(is_20_j)} 20cm stocks across 2021-01-01..{dates[-1]} (RSS={rss_mb()} MB)...")

    vol_20j = np.where(ht[:, is_20_j] & (vol[:, is_20_j] > 0), vol[:, is_20_j], np.nan).astype(np.float32)
    vol_ma20_prev = np.vstack([np.full((1, len(is_20_j)), np.nan, np.float32), pd.DataFrame(vol_20j).rolling(20, min_periods=5).mean().to_numpy(np.float32)[:-1]])
    vol_prev = np.vstack([np.full((1, len(is_20_j)), np.nan, np.float32), vol[:, is_20_j][:-1]])
    zt_prev5 = np.vstack([np.zeros((1, len(is_20_j)), np.float32), pd.DataFrame(is_zt[:, is_20_j].astype(np.float32)).rolling(5, min_periods=1).sum().to_numpy(np.float32)[:-1]])
    ac_20j = ac[:, is_20_j]
    r5_prev = np.full_like(ac_20j, np.nan)
    r5_prev[6:] = np.where(ac_20j[:-6] > 0, ac_20j[1:-5] / np.maximum(ac_20j[:-6], 1e-6) - 1.0, np.nan)

    th_hot = (alt["th_rk_r5"] >= 0.68) | (alt["th_rk_r1"] >= 0.78) | (alt["th_zt_3d"] >= 2)
    av_ti_20 = alt["theme_avail_ti"][is_20_j]

    t_start = int(np.searchsorted(dates, "2021-01-01", side="left"))
    rows = []
    for ti in range(t_start, T):
        ds = str(dates[ti])
        hot_ks = np.flatnonzero(th_hot[ti])
        if len(hot_ks) == 0:
            continue
        has_hot_th = np.any(av_ti_20[:, hot_ks] <= ti, axis=1)
        m = (
            has_hot_th
            & ht[ti, is_20_j]
            & (~is_st[ti, is_20_j])
            & (dl[ti, is_20_j] >= 20)
            & (hub["close_raw"][ti, is_20_j] >= 2.0)
            & (~is_zt[ti, is_20_j])
            & (~is_ldt[ti, is_20_j])
            & (fmv[ti, is_20_j] >= 5.0)
            & (fmv[ti, is_20_j] <= 150.0)
            & (amt[ti, is_20_j] >= 3500e4)
            & (ret1[ti, is_20_j] >= 0.040)
            & (ret1[ti, is_20_j] <= 0.198)
            & (zt_prev5[ti] == 0)
            & (np.nan_to_num(r5_prev[ti], nan=9.0) <= 0.22)
        )
        for jj_idx in np.flatnonzero(m):
            j = int(is_20_j[jj_idx])
            v_cur = float(vol[ti, j])
            vr_p = v_cur / max(float(vol_prev[ti, jj_idx]), 1.0) if np.isfinite(vol_prev[ti, jj_idx]) and vol_prev[ti, jj_idx] > 0 else 0.0
            vr_20 = v_cur / max(float(vol_ma20_prev[ti, jj_idx]), 1.0) if np.isfinite(vol_ma20_prev[ti, jj_idx]) and vol_ma20_prev[ti, jj_idx] > 0 else 0.0
            if max(vr_p, vr_20) < 1.35:
                continue
            c6 = str(codes[j])
            if is_tox_reg_blocked(env, ti, c6, "EOD"):
                continue
            rows.append({
                "sig_date": ds, "code": c6, "ticker": str(tickers[j]),
                "e3_raw_vol_surge": float(max(vr_p, vr_20)),
                "e3_raw_r5_prev": float(r5_prev[ti, jj_idx]),
            })
    df_cand = pd.DataFrame(rows)
    print(f"[E3 Raw] Extracted {len(df_cand)} raw E3 candidates (RSS={rss_mb()} MB)")
    return df_cand


def add_e3_specific_factors(df: pd.DataFrame, env: dict, shared_cat: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    hub = env["hub"]
    T, N = hub["T"], hub["N"]
    d2i, c2j = hub["d2i"], hub["c2j"]
    ti_a = np.array([d2i[str(d)] for d in df["sig_date"]], dtype=np.int32)
    j_a = np.array([c2j[str(c).zfill(6)] for c in df["code"]], dtype=np.int32)

    ac_v = hub["ac_ff"][ti_a, j_a]; ao_v = hub["ao"][ti_a, j_a]
    ah_v = hub["ah_u"][ti_a, j_a]; al_v = hub["al_u"][ti_a, j_a]
    vwap_px = 0.25 * (ao_v + ah_v + al_v + ac_v)

    extra = {
        "e3_vol_surge_max": df["e3_raw_vol_surge"].to_numpy(np.float32),
        "e3_vwap_gain_pct": (ac_v / np.maximum(vwap_px, 1e-6) - 1.0).astype(np.float32),
        "e3_body_to_amp": (np.abs(ac_v - ao_v) / np.maximum(ah_v - al_v, 1e-6)).astype(np.float32),
        "e3_open_to_low_pct": (ao_v / np.maximum(al_v, 1e-6) - 1.0).astype(np.float32),
        "e3_c20_theme_hot": (df["d7_th_20cm_share"] * df["d7_th_zt_3d"]).to_numpy(np.float32),
        "e3_theme_lag_catchup": ((df["d7_th_rk_r5"] - 0.5) * np.clip(-df["d1_r5_prev"], -0.2, 0.3)).to_numpy(np.float32),
        "e3_csec_catchup_spread": ((df["d4_c_sec_score"] / 32.0) * np.clip(df["d4_sw2_r5"] - df["d1_r5_prev"], -0.3, 0.4)).to_numpy(np.float32),
        "e3_heat_jump_x_lowpos": (df["d5_inst_lead_cs"] * (1.0 - df["d1_pos60"])).to_numpy(np.float32),
        "e3_us_20cm_firstmove": (np.clip(df["d6_us_chain_r20"], -0.2, 0.5) * (1.0 - df["d1_pos120"]) * np.clip(df["d1_ret1"], 0.0, 0.2)).to_numpy(np.float32),
        "e3_kpl_pulse_x_room": (np.log1p(df["d7_kpl_in20d"]) * np.clip(df["d2_hr10_t"], 0.0, 1.0)).to_numpy(np.float32),
        "e3_anti_lhasa_inst": ((1.0 - df["d3_lhasa_max_10d"]) * (0.5 + 0.5 * (df["d3_ths_cap_in_10d"] > 0))).to_numpy(np.float32),
        "e3_anti_trap_composite": (df["d6_s5a_strict"] + df["d7_kpl_dying_pulse"] + df["d3_lhb_surf_trap"] + df["d8_xq_crowd_trap"] + df["d1_clx_mine"]).to_numpy(np.float32),
        "e3_small_rfmv_x_lock": ((df["d1_lock10_merged"] / 100.0) / (1.0 + df["d1_real_free_mcap"] / 20.0)).to_numpy(np.float32),
        "e3_dragon_leader_gap": np.clip(df["d7_th_dragon_r10"] - df["d1_r10_prev"], -0.5, 1.5).to_numpy(np.float32),
        "e3_zt20_eco_x_ret_turn": (df["d9_yest_zt20_wr"] * df["d10_ret_per_rturn_x_clv"]).to_numpy(np.float32),
        "e3_sec_btm_x_reig": (np.clip(-df["d4_sw2_dd120"], 0.0, 0.5) * np.clip(df["d6_reig_ratio"], 0.0, 4.0)).to_numpy(np.float32),
        "e3_neg_chase_bias": (-np.maximum(df["d1_bias_ma20"], 0.0) * (1.0 + df["d8_xq_cs_5d"])).to_numpy(np.float32),
        "e3_hr10_headroom_bell": np.exp(-((df["d2_hr10_t"] - 0.85) / 0.25) ** 2).to_numpy(np.float32),
        "t1o_e3_open_sweet_bell": (df["t1o_can_buy"] * np.exp(-((df["t1o_gap_pct"] - 0.015) / 0.03) ** 2)).to_numpy(np.float32),
        "t1o_e3_vs_etf_alpha": (df["t1o_can_buy"] * np.clip(df["t1o_gap_vs_etf"], -0.05, 0.08)).to_numpy(np.float32),
    }
    for k, v in extra.items():
        df[k] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    assert_zero_fin_compliance(df)

    meta = shared_cat[["factor", "dimension", "description"]].to_dict("records")
    for k in extra:
        dim = "D10_nonlin_ortho_inter" if ("_x_" in k or "_bell" in k or "composite" in k or k.startswith("t1o_")) else "D2_abn_room_wave"
        meta.append({"factor": k, "dimension": dim, "description": f"E3 specific {k}"})
    return df, meta


def main() -> None:
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    env = build_shared_env("2020-01-02", "2026-12-02", True)
    export_market_calendar(env, TRACK_DIR)
    raw = build_raw_e3_candidates(env)
    enr, cat = enrich_chunked(raw, env, mode="e3", chunk_size=3500)
    enr, meta = add_e3_specific_factors(enr, env, cat)
    full = attach_causal_fwd_paths(enr, env)
    # 5d IS return target strictly inside IS for factor atlas ranking only
    p0 = full["t0_p_in"].to_numpy(float)
    p5 = full["f_ac_5"].to_numpy(float)
    full["is_5d_eod_ret"] = np.where((p0 > 0) & np.isfinite(p5) & (full["f_ht_5"] == 1), p5 / np.maximum(p0, 1e-6) - 1.0, np.nan)
    p_iv, _ = save_split_lockbox(full, TRACK_DIR, "e3")
    iv_df = pd.read_parquet(p_iv)
    compute_is_factor_atlas(iv_df, meta, TRACK_DIR / "factor_atlas_200plus.csv", target_col="is_5d_eod_ret")
    print(f"[build_e3_pool] DONE | Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
