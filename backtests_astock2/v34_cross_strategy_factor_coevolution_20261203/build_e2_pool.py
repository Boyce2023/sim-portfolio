#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_e2_pool.py — Build Pure Zero-Financial PIT Pool for 「缩量二波」 (E2_CoEv).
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

from _zflib_core import assert_zero_fin_compliance, roll_min, roll_sum, rss_mb  # noqa: E402
from shared_zero_fin_factor_lib import build_shared_env, is_tox_reg_blocked  # noqa: E402
from _pool_utils import (  # noqa: E402
    attach_causal_fwd_paths, compute_is_factor_atlas, enrich_chunked,
    export_market_calendar, save_split_lockbox,
)

TRACK_DIR = LIB_DIR / "track_e2_coev"


def build_raw_e2_candidates(env: dict) -> pd.DataFrame:
    hub, alt = env["hub"], env["alt"]
    T, N = hub["T"], hub["N"]
    dates, codes, tickers = hub["dates"], hub["codes"], hub["tickers"]
    ht, is_st, dl = hub["ht"], hub["is_st"], hub["days_listed"]
    ac, ao, ah, al, vol, amt = hub["ac_ff"], hub["ao"], hub["ah_u"], hub["al_u"], hub["vol"], hub["amt"]
    ret1, is_zt, is_ldt, zt_str = hub["ret1"], hub["is_zt"], hub["is_locked_dt"], hub["zt_streak"]
    bid = hub["board_id"]

    print(f"[E2 Raw] Precomputing causal wave-1 monster masks (RSS={rss_mb()} MB)...")
    # Precompute daily market amount rank <= 30, 15d low, zt_20, bigyang_20, amt_ma5, SW2 g15 leader
    amt_rk_le30 = np.zeros((T, N), dtype=bool)
    for ti in range(T):
        ok = ht[ti] & (bid != 4) & (amt[ti] > 0)
        js = np.flatnonzero(ok)
        if len(js) >= 30:
            top30 = js[np.argsort(-amt[ti, js], kind="mergesort")[:30]]
            amt_rk_le30[ti, top30] = True

    wave_gain = np.zeros((T, N), dtype=np.float32)
    m_hb = np.zeros((T, N), dtype=bool)
    m_bc = np.zeros((T, N), dtype=bool)
    monster_pk = np.zeros((T, N), dtype=bool)
    mkt_max_st = hub["mkt_max_streak"][:, None]
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        ht_c = ht[:, c0:c1]; st_c = is_st[:, c0:c1]; b_c = bid[None, c0:c1] != 4
        ac_c = ac[:, c0:c1]; ao_c = ao[:, c0:c1]; al_c = al[:, c0:c1]; amt_c = amt[:, c0:c1]
        zt_c = is_zt[:, c0:c1]; zs_c = zt_str[:, c0:c1]; r1_c = ret1[:, c0:c1]
        al15_c = pd.DataFrame(np.where(ht_c, al_c, np.nan)).rolling(15, min_periods=1).min().to_numpy(np.float32)
        amt_ma5_c = pd.DataFrame(np.where(ht_c, amt_c, np.nan)).rolling(5, min_periods=1).mean().to_numpy(np.float32)
        zt20_c = pd.DataFrame(zt_c.astype(np.int16)).rolling(20, min_periods=1).sum().to_numpy(np.int16)
        by_c = ht_c & (r1_c >= 0.075) & (ac_c > ao_c)
        by20_c = pd.DataFrame(by_c.astype(np.int16)).rolling(20, min_periods=1).sum().to_numpy(np.int16)
        g15_c = np.full_like(ac_c, np.nan)
        p15 = ac_c[:-15]
        g15_c[15:] = np.where(ht_c[15:] & (p15 > 0), ac_c[15:] / np.maximum(p15, 1e-6) - 1.0, np.nan)
        wg_c = np.where(al15_c > 0, ac_c / np.maximum(al15_c, 1e-6) - 1.0, 0.0).astype(np.float32)
        wave_gain[:, c0:c1] = wg_c
        hb_c = (zs_c >= 4) | ((zs_c >= 3) & (zs_c >= mkt_max_st))
        tm_c = (wg_c >= 0.50) & ((zt20_c >= 2) | (by20_c >= 1)) & (amt_c >= 3e8)
        bc_c = (wg_c >= 0.40) & ((amt_c >= 10e8) | amt_rk_le30[:, c0:c1]) & (amt_ma5_c >= 5e8)
        lp_c = (g15_c >= 0.35) & (zt20_c >= 1)
        m_hb[:, c0:c1] = hb_c
        m_bc[:, c0:c1] = bc_c
        monster_pk[:, c0:c1] = (hb_c | tm_c | bc_c | lp_c) & ht_c & (~st_c) & b_c
    del amt_rk_le30
    gc.collect()

    rng = np.maximum(ah - al, 1e-6)
    clv = np.where(ht, (ac - al) / rng, 0.5)
    lsh = np.where(ht, (np.minimum(ao, ac) - al) / rng, 0.0)
    t_start = int(np.searchsorted(dates, "2021-01-01", side="left"))

    rows = []
    for ti in range(t_start, T):
        ds = str(dates[ti])
        cand_js = np.flatnonzero(ht[ti] & (~is_st[ti]) & (dl[ti] >= 30) & (bid != 4) & (amt[ti] >= 5000e4) & (~is_ldt[ti]))
        if len(cand_js) == 0:
            continue
        # Quick prefilter: at least one monster_pk in [ti-18 .. ti-2]
        pk_any = np.any(monster_pk[max(0, ti - 18) : ti - 1, cand_js], axis=0)
        for j in cand_js[pk_any]:
            lo_pk = max(0, ti - 18)
            pks = np.flatnonzero(monster_pk[lo_pk : ti - 1, j]) + lo_pk
            pk = int(pks[int(np.argmax(ah[pks, j]))])
            w = ti - pk
            if w < 2 or w > 18:
                continue
            pk_px = float(ah[pk, j])
            if not (np.isfinite(pk_px) and pk_px > 0):
                continue
            pb = float(ac[ti, j] / pk_px - 1.0)
            if pb > 0.05 or pb < -0.32:
                continue
            pk_vol = float(np.max(vol[max(0, pk - 1) : min(ti, pk + 2), j]))
            shr = float(vol[ti, j] / max(pk_vol, 1.0))
            shr_m5 = float(vol[ti, j] / max(float(np.mean(vol[max(0, pk - 2) : pk + 1, j])), 1.0))
            min_shr_w = float(np.min(vol[pk + 1 : ti + 1, j]) / max(pk_vol, 1.0))
            r1 = float(ret1[ti, j]) if np.isfinite(ret1[ti, j]) else 0.0
            wg = float(wave_gain[pk, j])
            is_20j = int(bid[j] in (2, 3))

            b1 = (3 <= w <= 15) and (shr <= 0.45) and (-0.28 <= pb <= -0.05) and (abs(r1) <= 0.04)
            b2 = (2 <= w <= 14) and (shr <= 0.55) and (-0.25 <= pb <= -0.03) and (abs(r1) <= 0.03) and (float(lsh[ti, j]) >= 0.32)
            b3 = (4 <= w <= 15) and (shr <= 0.50) and (-0.25 <= pb <= -0.02) and (float(np.nanstd(ret1[ti - 2 : ti + 1, j])) <= 0.025)
            b4 = (2 <= w <= 14) and (ti - 1 > pk) and (float(np.min(vol[pk + 1 : ti, j]) / max(pk_vol, 1.0)) <= 0.55) and (r1 >= 0.04) and (float(clv[ti, j]) >= 0.68)
            b5 = (is_20j == 1) and (2 <= w <= 15) and (shr <= 0.60) and (-0.30 <= pb <= -0.04) and (wg >= 0.35)
            b6 = (3 <= w <= 12) and (pb >= -0.10) and (shr <= 0.50) and (wg >= 0.45)
            if not (b1 or b2 or b3 or b4 or b5 or b6):
                continue

            c6 = str(codes[j])
            if is_tox_reg_blocked(env, ti, c6, "EOD"):
                continue

            m_lv = float(np.nanmin(ac[max(0, pk - 15) : pk + 1, j]))
            if not np.isfinite(m_lv):
                m_lv = float(ac[pk, j])
            retr = float((pk_px - ac[ti, j]) / max(pk_px - m_lv, 1e-6))
            zt_p_rec = alt["zt_tape_map"].get((pk, int(j)))
            rows.append({
                "sig_date": ds, "code": c6, "ticker": str(tickers[j]),
                "e2_w_since_pk": float(w),
                "e2_pk_ti": int(pk),
                "e2_pk_zt_streak": float(np.max(zt_str[max(0, pk - 2) : pk + 1, j])),
                "e2_pk_amt_yi": float(amt[pk, j] / 1e8),
                "e2_wave_gain_pk": wg,
                "e2_shrink_vs_pk": shr,
                "e2_shrink_vs_m5": shr_m5,
                "e2_min_shrink_in_w": min_shr_w,
                "e2_pullback_pct": pb,
                "e2_retrace_of_wave": float(np.clip(retr, 0.0, 2.0)),
                "e2_hr10_release_since_pk": float(hub["hr10_pit"][ti, j] - hub["hr10_pit"][pk, j]),
                "e2_is_b1": float(b1), "e2_is_b2": float(b2), "e2_is_b3": float(b3),
                "e2_is_b4": float(b4), "e2_is_b5": float(b5), "e2_is_b6": float(b6),
                "e2_is_m_hb": float(m_hb[pk, j]), "e2_is_m_bc": float(m_bc[pk, j]),
                "e2_pk_seal_min": float(zt_p_rec[0]) if (zt_p_rec and np.isfinite(zt_p_rec[0])) else 900.0,
                "e2_pk_open_cnt": float(zt_p_rec[1]) if zt_p_rec else 0.0,
            })

    del m_hb, m_bc, monster_pk, wave_gain
    gc.collect()
    df_cand = pd.DataFrame(rows)
    print(f"[E2 Raw] Extracted {len(df_cand)} raw E2 candidates (RSS={rss_mb()} MB)")
    return df_cand


def add_e2_specific_factors(df: pd.DataFrame, env: dict, shared_cat: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    extra_cols = [c for c in df.columns if c.startswith("e2_") and c != "e2_pk_ti"]
    e2_inter = {
        "e2_above_ma10": (df["d1_bias_ma10"] >= -0.02).astype(np.float32),
        "e2_above_ma20": (df["d1_bias_ma20"] >= -0.02).astype(np.float32),
        "e2_csec_deep_x_shrink": (np.clip(-df["d4_sw2_dd120"], 0.0, 0.5) * np.clip(1.0 - df["e2_shrink_vs_pk"], 0.0, 1.0)).astype(np.float32),
        "e2_heat_x_clean_youzi": (df["d5_inst_lead_cs"] * (1.0 - df["d3_lhasa_max_10d"]) * np.clip(1.0 - df["e2_shrink_vs_pk"], 0.0, 1.0)).astype(np.float32),
        "e2_kpl_pulse_x_room": (np.log1p(df["d7_kpl_in20d"]) * np.clip(df["d2_hr10_t"], 0.0, 1.0)).astype(np.float32),
        "e2_us_chain_x_wave2": (np.clip(df["d6_us_chain_r20"], -0.2, 0.5) * df["d7_th_dragon_wave2"]).to_numpy(np.float32),
        "e2_anti_lhasa_rebound": ((1.0 - df["d3_lhasa_max_10d"]) * np.clip(df["e2_hr10_release_since_pk"], -0.3, 0.8)).astype(np.float32),
        "e2_anti_trap_composite": (df["d6_s5a_strict"] + df["d7_kpl_dying_pulse"] + df["d3_lhb_surf_trap"] + df["d8_xq_crowd_trap"] + df["d1_clx_mine"]).astype(np.float32),
        "e2_shrink_bell": np.exp(-((df["e2_shrink_vs_pk"] - 0.35) / 0.15) ** 2).astype(np.float32),
        "e2_pullback_bell": np.exp(-((df["e2_pullback_pct"] + 0.12) / 0.07) ** 2).astype(np.float32),
        "t1o_e2_open_dip_bell": (df["t1o_can_buy"] * np.exp(-((df["t1o_gap_pct"] + 0.015) / 0.03) ** 2)).astype(np.float32),
        "t1o_e2_chase_gap_trap": (df["t1o_can_buy"] * (df["t1o_gap_pct"] >= 0.045)).astype(np.float32),
    }
    for k, v in e2_inter.items():
        df[k] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    if "e2_pk_ti" in df.columns:
        df = df.drop(columns=["e2_pk_ti"])
    assert_zero_fin_compliance(df)

    meta = shared_cat[["factor", "dimension", "description"]].to_dict("records")
    for k in extra_cols + list(e2_inter.keys()):
        dim = "D10_nonlin_ortho_inter" if ("_x_" in k or "_bell" in k or "composite" in k or k.startswith("t1o_")) else "D2_abn_room_wave"
        meta.append({"factor": k, "dimension": dim, "description": f"E2 specific {k}"})
    return df, meta


def main() -> None:
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    env = build_shared_env("2020-01-02", "2026-12-02", True)
    export_market_calendar(env, TRACK_DIR)
    raw = build_raw_e2_candidates(env)
    enr, cat = enrich_chunked(raw, env, mode="e2", chunk_size=3500)
    enr, meta = add_e2_specific_factors(enr, env, cat)
    full = attach_causal_fwd_paths(enr, env)
    p0 = full["t0_p_in"].to_numpy(float)
    p5 = full["f_ac_5"].to_numpy(float)
    full["is_5d_eod_ret"] = np.where((p0 > 0) & np.isfinite(p5) & (full["f_ht_5"] == 1), p5 / np.maximum(p0, 1e-6) - 1.0, np.nan)
    p_iv, _ = save_split_lockbox(full, TRACK_DIR, "e2")
    iv_df = pd.read_parquet(p_iv)
    compute_is_factor_atlas(iv_df, meta, TRACK_DIR / "factor_atlas_200plus.csv", target_col="is_5d_eod_ret")
    print(f"[build_e2_pool] DONE | Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
