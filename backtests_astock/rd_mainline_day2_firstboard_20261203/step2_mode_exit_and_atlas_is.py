#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_mode_exit_and_atlas_is.py
================================
Step 2 & Step 3 (STRICTLY IS ONLY: buy_date <= '2023-12-31'):
  1. Audits 5m bar coverage across Mother Pool (proving why Mode C 5m breakout cannot be unbiasedly tested on 5Y).
  2. Compares Buy Modes (Mode A OPEN_0925, Mode B HIT_ZT incl 100% broken denominator, Mode D EOD_1455)
     x Exit Trees (D2C, D3C, D5C, ZT_EXTEND, SMART_CUT_TRAIL, MA5_TREND, MA10_TREND)
     independently on 10cm and 20cm in IS.
  3. Evaluates ALL >= 230 strictly PIT factors across all 9 dimensions strictly inside IS_21_23,
     capturing linear IC, Q5-Q1 spread, 2021 vs 2022/2023 consistency, middle sweet-spot non-linearity,
     and 10%-tail landmine deduction power. Saves `factor_atlas_200plus.csv`.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _engine as eng  # noqa: E402

NON_FACTORS = {
    "date", "code6", "name", "mkt", "sig_date", "buy_date", "prev_date",
    "best_sub_id", "best_sub_id_nb", "sig_ti", "buy_ti", "j", "is_20cm",
    "buy_has_trade", "buy_is_st", "buy_is_yizi", "buy_is_zt", "buy_is_dt",
    "buy_lim", "buy_hi_ret", "buy_inst_seal", "buy_ok_0925", "buy_touch_zt", "eod_ok",
    "tox_90d_exact_0925",
    "r_open_d2c", "r_open_d3c", "r_open_d5c", "r_open_ztext",
    "r_touch_d2c", "r_touch_ztext", "r_eod_d1c", "r_eod_d2c", "r_eod_d4c",
    "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
    "is_st", "is_zt", "is_yizi", "is_dt", "streak",
    "first_seal_hhmm", "reopen_cnt", "seal_ratio", "prev_hi20_adj",
}


def assign_dim(col: str) -> str:
    c = col.lower()
    if c.startswith("ix_"):
        return "D9_Interactions"
    if c.startswith("eod_"):
        return "D3_EOD_Intraday"
    if c.startswith("reg_risk") or c.startswith("reg_letter") or c.startswith("halt_") or c in ("zdjk_active", "tox_90d", "reg_total_10d", "clean_reg_flag") or c.startswith("mkt_") or c.startswith("c300_"):
        return "D8_RegToxCycle"
    if c.startswith("ih_") or c.startswith("reg_"):
        return "D7_CrossSourceHeat"
    if c.startswith("mainop_") or c.startswith("kpl_") or c.startswith("ir_") or c.startswith("broker_") or c.startswith("comm_") or c.startswith("fund_") or c == "top50_pm_cnt":
        return "D6_ConceptPureIRBroker"
    if c.startswith("lhb_") or c.startswith("ths_") or c.startswith("mg_") or c.startswith("rz") or c.startswith("margin") or c.startswith("prev_lhb_") or c == "prev_rzjme_yi":
        return "D5_SmartMoneyLHB_Margin"
    if "zt" in c or "streak" in c or "seal" in c or "reopen" in c or "broken" in c:
        return "D4_ZTHistoryGene"
    if c.startswith("buy_op") or c.startswith("t_pion_") or c.startswith("t_nonzt_") or c.startswith("t_mkt_") or c.startswith("t_sub_") or c.startswith("t_is_"):
        return "D3_AuctionMicro"
    if c.startswith("best_sub_") or c.startswith("sw2_") or c.startswith("dual_") or c.startswith("any_") or c.startswith("all_") or c.startswith("prev_best_") or c.startswith("prev_dual_") or c.startswith("prev_any_") or c.startswith("ml_") or c in ("ml_has_sub", "n_sub_match", "n_sub_q1"):
        return "D1_MainlineReflex"
    return "D2_PriceChipStruct"


def eval_factor_pool_rich(sub: pd.DataFrame, factor_cols: list[str], ret_col: str, track_name: str) -> list[dict[str, Any]]:
    g = sub[sub[ret_col].notna()].copy()
    y = g[ret_col].to_numpy(np.float64)
    zt_y = g["buy_is_zt"].to_numpy(np.float64)
    yr = g["buy_date"].str[:4].to_numpy()
    m21, m22, m23 = yr == "2021", yr == "2022", yr == "2023"

    rows = []
    for col in factor_cols:
        xr = g[col]
        x = xr.to_numpy(np.float64) if xr.dtype == bool else pd.to_numeric(xr, errors="coerce").to_numpy(np.float64)
        ok = np.isfinite(x)
        n_ok = int(ok.sum())
        if n_ok < 80 or np.std(x[ok]) < 1e-12:
            rows.append({
                "track": track_name, "factor": col, "dim": assign_dim(col), "n_valid": n_ok,
                "cov_pct": round(n_ok / max(1, len(g)) * 100.0, 1),
                "ic": 0.0, "spread_bps": 0.0, "t_stat": 0.0, "zt_spread_pp": 0.0,
                "mid_sweet_bps": 0.0, "bot10_diff_bps": 0.0, "top10_diff_bps": 0.0,
                "ic_21": 0.0, "ic_22": 0.0, "ic_23": 0.0, "yr_same_sign": 0, "bull21_bear_same": 0,
            })
            continue
        xv, yv, zv = x[ok], y[ok], zt_y[ok]
        ic, _ = stats.spearmanr(xv, yv)
        ic = 0.0 if not np.isfinite(ic) else float(ic)

        ics_y = []
        for my in (m21, m22, m23):
            oky = ok & my
            if oky.sum() >= 25 and np.std(x[oky]) > 1e-12:
                icy, _ = stats.spearmanr(x[oky], y[oky])
                ics_y.append(0.0 if not np.isfinite(icy) else float(icy))
            else:
                ics_y.append(0.0)
        sign_m = 1 if ic > 0 else (-1 if ic < 0 else 0)
        yr_same = sum(1 for v in ics_y if (v * sign_m) > 0)
        bear_avg = 0.5 * (ics_y[1] + ics_y[2])
        b21_same = int((ics_y[0] * bear_avg) > 0)

        nunq = len(np.unique(xv))
        mid_sweet_bps = 0.0
        bot10_diff_bps = 0.0
        top10_diff_bps = 0.0
        if nunq >= 10:
            q10, q20, q80, q90 = np.quantile(xv, [0.10, 0.20, 0.80, 0.90])
            hi_m = xv >= q80 if q80 > q20 else xv > np.median(xv)
            lo_m = xv <= q20 if q80 > q20 else xv <= np.median(xv)
            mid_m = (~hi_m) & (~lo_m)
            if mid_m.sum() >= 20 and (hi_m | lo_m).sum() >= 20:
                mid_sweet_bps = float((np.mean(yv[mid_m]) - np.mean(yv[hi_m | lo_m])) * 1e4)
            b10 = xv <= q10
            t10 = xv >= q90
            if b10.sum() >= 15 and (~b10).sum() >= 30:
                bot10_diff_bps = float((np.mean(yv[b10]) - np.mean(yv[~b10])) * 1e4)
            if t10.sum() >= 15 and (~t10).sum() >= 30:
                top10_diff_bps = float((np.mean(yv[t10]) - np.mean(yv[~t10])) * 1e4)
        else:
            med = np.median(xv)
            hi_m = xv > med if (xv > med).sum() >= 15 else xv >= np.max(xv)
            lo_m = xv <= med if (xv <= med).sum() >= 15 else xv <= np.min(xv)
            if hi_m.sum() >= 15 and lo_m.sum() >= 15:
                top10_diff_bps = float((np.mean(yv[hi_m]) - np.mean(yv[lo_m])) * 1e4)
                bot10_diff_bps = -top10_diff_bps

        if hi_m.sum() >= 15 and lo_m.sum() >= 15:
            hi_g, lo_g = yv[hi_m], yv[lo_m]
            sp_bps = float((np.mean(hi_g) - np.mean(lo_g)) * 1e4)
            zt_sp = float((np.mean(zv[hi_m]) - np.mean(zv[lo_m])) * 100.0)
            t_res = stats.ttest_ind(hi_g, lo_g, equal_var=False)
            t_val = 0.0 if not np.isfinite(t_res.statistic) else float(t_res.statistic)
        else:
            sp_bps, zt_sp, t_val = 0.0, 0.0, 0.0

        rows.append({
            "track": track_name, "factor": col, "dim": assign_dim(col),
            "n_valid": n_ok, "cov_pct": round(n_ok / max(1, len(g)) * 100.0, 1),
            "ic": round(ic, 4), "spread_bps": round(sp_bps, 1), "t_stat": round(t_val, 2),
            "zt_spread_pp": round(zt_sp, 2),
            "mid_sweet_bps": round(mid_sweet_bps, 1),
            "bot10_diff_bps": round(bot10_diff_bps, 1),
            "top10_diff_bps": round(top10_diff_bps, 1),
            "ic_21": round(ics_y[0], 4), "ic_22": round(ics_y[1], 4), "ic_23": round(ics_y[2], 4),
            "yr_same_sign": int(yr_same), "bull21_bear_same": int(b21_same),
        })
    return rows


def main() -> None:
    t0 = time.time()
    print("[Step 2 & 3] Loading Mother Pool & strictly slicing IS_21_23 <= 2023-12-31 ...", flush=True)
    ctx_is = eng.build_pit_context("2023-12-31")
    df_all = pd.read_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet")
    is_df = df_all[df_all["buy_date"] <= "2023-12-31"].copy().reset_index(drop=True)
    is_df["buy_ti"] = is_df["buy_date"].map(ctx_is["d2i"]).astype(np.int32)
    is_df["j"] = is_df["code6"].map(ctx_is["c2j"]).astype(np.int32)
    del df_all

    # 1. Exact 5m bar coverage audit in IS
    p5m = pd.read_parquet(eng.DATA_DIR / "all_strategies_5m_complete_pit.parquet", columns=["c6", "date"]).drop_duplicates()
    p5m_set = set(zip(p5m["date"], p5m["c6"]))
    has_5m = np.array([((d, c) in p5m_set) for d, c in zip(is_df["buy_date"], is_df["code6"])])
    cov_5m = {}
    for brd, mb in [("10cm", is_df["is_20cm"] == 0), ("20cm", is_df["is_20cm"] == 1)]:
        m_op = mb & is_df["buy_ok_0925"]
        m_tz_seal = mb & is_df["buy_touch_zt"] & is_df["buy_is_zt"]
        m_tz_brk = mb & is_df["buy_touch_zt"] & (~is_df["buy_is_zt"])
        m_eo = mb & is_df["eod_ok"]
        cov_5m[brd] = {
            "open_0925_n": int(m_op.sum()), "open_5m_cov_pct": round(float(has_5m[m_op].mean() * 100), 2),
            "touch_zt_sealed_n": int(m_tz_seal.sum()), "touch_zt_sealed_5m_pct": round(float(has_5m[m_tz_seal].mean() * 100), 2),
            "touch_zt_broken_n": int(m_tz_brk.sum()), "touch_zt_broken_5m_pct": round(float(has_5m[m_tz_brk].mean() * 100), 2),
            "eod_nonzt_n": int(m_eo.sum()), "eod_nonzt_5m_cov_pct": round(float(has_5m[m_eo].mean() * 100), 2),
        }
    print("  [5m Coverage Audit in IS]:", json.dumps(cov_5m, indent=2), flush=True)

    # 2. Mode x Exit Tree Matrix inside IS Strong-Mainline subset (best_sub_t4_nb >= 60 & no_brk)
    exit_cfgs = {
        "D2C": {"mode": "FIXED_HOLD", "hold_days": 1, "max_hold": 1},
        "D3C": {"mode": "FIXED_HOLD", "hold_days": 2, "max_hold": 2},
        "D5C": {"mode": "FIXED_HOLD", "hold_days": 4, "max_hold": 4},
        "ZT_EXT4": {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4},
        "ZT_BRKCUT": {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4, "broken_open_cut": -0.01},
        "MA5_TREND": {"mode": "MA_TREND", "hold_days": 1, "max_hold": 6, "ma_len": 5},
        "SMART_TRAIL": {"mode": "SMART_ZT_TRAIL", "hold_days": 1, "max_hold": 6, "ma_len": 5, "trail_arm": 0.12, "trail_dd": 0.05, "broken_open_cut": 0.0},
    }
    mode_exit_rows = []
    strong_ml = (is_df["best_sub_t4_nb"] >= 60.0) & (is_df["best_sub_nb_brk"] == 0) & ((is_df["any_q1"] == 1) | (is_df["any_q2"] == 1))
    for brd, mb in [("10cm", is_df["is_20cm"] == 0), ("20cm", is_df["is_20cm"] == 1)]:
        # Mode A (OPEN_0925 with op >= +1% filter vs all, sample up to 3000 for speed)
        sub_op = is_df[mb & strong_ml & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] >= 0.01)].copy()
        if len(sub_op) > 3000:
            sub_op = sub_op.sample(3000, random_state=42)
        # Mode B (HIT_ZT all touched in strong_ml)
        sub_tz = is_df[mb & strong_ml & is_df["buy_touch_zt"]].copy()
        # Mode D (EOD_1455 with intraday surge >= +3% in 10cm / >= +5% in 20cm)
        min_cl = 0.03 if brd == "10cm" else 0.05
        sub_eo = is_df[mb & strong_ml & is_df["eod_ok"] & (is_df["eod_cl_ret"] >= min_cl)].copy()
        if len(sub_eo) > 3000:
            sub_eo = sub_eo.sample(3000, random_state=42)

        for mode_lbl, bmode, fee_rt, df_m in [
            ("ModeA_OPEN_0925_op>=1%", "OPEN", 0.0080, sub_op),
            ("ModeB_HIT_ZT_all", "TOUCH_ZT", 0.0080, sub_tz),
            ("ModeD_EOD_1455_surge", "EOD_1455", 0.0030, sub_eo),
        ]:
            for ex_nm, ecfg in exit_cfgs.items():
                rets = []
                for r in df_m.itertuples(index=False):
                    sr = eng.simulate_trade_causal(ctx_is, int(r.buy_ti), int(r.j), buy_mode=bmode, exit_cfg=ecfg, fee_rt=fee_rt)
                    if sr is not None:
                        rets.append(sr["net_ret"])
                if not rets:
                    continue
                arr = np.array(rets, float)
                w, l = arr[arr > 0], arr[arr <= 0]
                plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else 0.0
                mode_exit_rows.append({
                    "board": brd, "mode": mode_lbl, "exit": ex_nm, "fee_bps": int(fee_rt * 1e4),
                    "n": len(arr), "wr_pct": round(float((arr > 0).mean() * 100), 1),
                    "mean_pct": round(float(arr.mean() * 100), 2), "plr": round(plr, 2),
                })

    me_df = pd.DataFrame(mode_exit_rows)
    print("\n=== [IS Mode x Exit Tree Matrix (Strong Mainline t4_nb>=60, no_brk, Q1/Q2)] ===")
    print(me_df.to_string(index=False))

    # 3. Full >= 230 Unique PIT Factor Atlas strictly on IS_21_23
    all_num_cols = [c for c in is_df.columns if c not in NON_FACTORS and (pd.api.types.is_numeric_dtype(is_df[c]) or is_df[c].dtype == bool)]
    pit_0925_cols = [c for c in all_num_cols if not c.startswith("eod_")]
    eod_only_cols = all_num_cols
    print(f"\n[Step 3] Evaluating {len(pit_0925_cols)} strictly 09:25 PIT factors (+ {len(eod_only_cols)-len(pit_0925_cols)} EOD-1455 factors) across 10cm & 20cm in IS...", flush=True)
    assert len(pit_0925_cols) >= 200, f"Need >=200 unique PIT factors, got {len(pit_0925_cols)}"

    tracks = [
        ("10CM_OPEN_ZTEXT", is_df[(is_df["is_20cm"] == 0) & is_df["buy_ok_0925"]], "r_open_ztext", pit_0925_cols),
        ("10CM_OPEN_D5C", is_df[(is_df["is_20cm"] == 0) & is_df["buy_ok_0925"]], "r_open_d5c", pit_0925_cols),
        ("10CM_HIT_ZT", is_df[(is_df["is_20cm"] == 0) & is_df["buy_touch_zt"]], "r_touch_ztext", pit_0925_cols),
        ("10CM_EOD_D4C", is_df[(is_df["is_20cm"] == 0) & is_df["eod_ok"] & (is_df["eod_cl_ret"] >= 0.02)], "r_eod_d4c", eod_only_cols),
        ("20CM_OPEN_ZTEXT", is_df[(is_df["is_20cm"] == 1) & is_df["buy_ok_0925"]], "r_open_ztext", pit_0925_cols),
        ("20CM_OPEN_D5C", is_df[(is_df["is_20cm"] == 1) & is_df["buy_ok_0925"]], "r_open_d5c", pit_0925_cols),
        ("20CM_HIT_ZT", is_df[(is_df["is_20cm"] == 1) & is_df["buy_touch_zt"]], "r_touch_ztext", pit_0925_cols),
        ("20CM_EOD_D4C", is_df[(is_df["is_20cm"] == 1) & is_df["eod_ok"] & (is_df["eod_cl_ret"] >= 0.03)], "r_eod_d4c", eod_only_cols),
    ]
    atlas_rows = []
    for tname, sub_t, rcol, fcols in tracks:
        print(f"  Scanning {tname} (n={len(sub_t):,})...", flush=True)
        atlas_rows.extend(eval_factor_pool_rich(sub_t, fcols, rcol, tname))

    atlas_df = pd.DataFrame(atlas_rows)
    atlas_df.to_csv(OUT_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"  Saved factor_atlas_200plus.csv: {len(atlas_df)} rows, unique factors={atlas_df['factor'].nunique()}", flush=True)

    # Save landscape JSON & print top highlights per track (linear, sweet-spot, poison!)
    (CACHE_DIR / "step2_is_landscape.json").write_text(
        json.dumps({"cov_5m": cov_5m, "mode_exit_matrix": mode_exit_rows, "n_pit_0925_factors": len(pit_0925_cols)}, indent=2),
        encoding="utf-8",
    )

    for tname in ["10CM_HIT_ZT", "10CM_OPEN_D5C", "10CM_EOD_D4C", "20CM_HIT_ZT", "20CM_OPEN_D5C", "20CM_EOD_D4C"]:
        sub_a = atlas_df[atlas_df["track"] == tname].copy()
        print(f"\n=== [{tname}] Top Linear (|spread|, bull21==bear or yr>=2) ===")
        top_lin = sub_a[sub_a["yr_same_sign"] >= 2].reindex(sub_a[sub_a["yr_same_sign"] >= 2]["spread_bps"].abs().sort_values(ascending=False).index).head(12)
        print(top_lin[["factor", "dim", "ic", "spread_bps", "t_stat", "zt_spread_pp", "yr_same_sign", "bull21_bear_same"]].to_string(index=False))

        print(f"  -- Top Sweet-Spot (|mid_sweet_bps|) & Tail Poison (bot10/top10 <= -80 bps) --")
        top_mid = sub_a.reindex(sub_a["mid_sweet_bps"].abs().sort_values(ascending=False).index).head(5)
        print(top_mid[["factor", "mid_sweet_bps", "ic", "spread_bps"]].to_string(index=False))
        sub_a["worst_tail_bps"] = np.minimum(sub_a["bot10_diff_bps"], sub_a["top10_diff_bps"])
        top_poi = sub_a.sort_values("worst_tail_bps").head(5)
        print(top_poi[["factor", "bot10_diff_bps", "top10_diff_bps", "ic", "bull21_bear_same"]].to_string(index=False))

    print(f"\n[Step 2 & 3 COMPLETE in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
