#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Task 1: Strictly PIT Bull Sector Early Catch State Machine & Evaluation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import fusion_common as fc  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def compute_sector_state_machine(th_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal PIT sector solidity, migration & state machine."""
    th = th_raw.sort_values(["theme_layer", "theme_id", "trade_date"]).reset_index(drop=True)
    g = th.groupby(["theme_layer", "theme_id"], sort=False)

    nc = np.maximum(th["n_const"].fillna(5.0).to_numpy(np.float64), 5.0)
    th["per_cap_solid"] = (
        th["eod_price_hike_cnt"].fillna(0)
        + th["eod_order_cat_cnt"].fillna(0)
        + th["eod_minutes_cnt"].fillna(0)
    ) / nc
    th["ema10_pc_solid"] = g["per_cap_solid"].transform(lambda s: s.ewm(span=10, min_periods=1).mean())
    th["ema10_sov"] = g["eod_sov_pct"].transform(lambda s: s.fillna(0).ewm(span=10, min_periods=1).mean())
    th["ema10_dig_r"] = g["eod_digit_ratio"].transform(lambda s: s.fillna(0).ewm(span=10, min_periods=1).mean())
    th["ema10_diff_r"] = (
        g["F_diffusion_new_5d"].transform(lambda s: s.fillna(0).ewm(span=10, min_periods=1).mean())
    ) / nc
    th["ema10_lhb_r"] = (
        g["F_lhb_inst_cnt_2d"].transform(lambda s: s.fillna(0).ewm(span=10, min_periods=1).mean())
    ) / nc
    th["ema10_rep"] = g["eod_repeat_ratio"].transform(lambda s: s.fillna(1.0).ewm(span=10, min_periods=1).mean())
    th["ema5_rel_sp"] = g["t2_rel_spread_2d"].transform(lambda s: s.fillna(0).ewm(span=5, min_periods=1).mean())

    th["amt_sh_10"] = g["amt_share"].transform(lambda s: s.fillna(0).rolling(10, min_periods=1).mean())
    th["amt_sh_40"] = g["amt_share"].transform(lambda s: s.fillna(0).rolling(40, min_periods=1).mean())
    th["mig_10_40"] = th["amt_sh_10"] / np.maximum(th["amt_sh_40"], 1e-5) - 1.0
    th["amt_sh_20"] = g["amt_share"].transform(lambda s: s.fillna(0).rolling(20, min_periods=1).mean())
    th["amt_sh_60"] = g["amt_share"].transform(lambda s: s.fillna(0).rolling(60, min_periods=1).mean())
    th["mig_20_60"] = th["amt_sh_20"] / np.maximum(th["amt_sh_60"], 1e-5) - 1.0

    def _roll_prod(s: pd.Series, w: int) -> pd.Series:
        arr = 1.0 + s.fillna(0.0).to_numpy(np.float64)
        out = np.zeros(len(arr), dtype=np.float64)
        for i in range(len(arr)):
            lo = max(0, i - w + 1)
            out[i] = float(np.prod(arr[lo:i + 1]) - 1.0)
        return pd.Series(out, index=s.index)

    th["cum_r_20d"] = g["theme_r1"].transform(lambda s: _roll_prod(s, 20))
    th["cum_r_60d"] = g["theme_r1"].transform(lambda s: _roll_prod(s, 60))

    rk_cols = [
        "ema10_pc_solid", "ema10_sov", "ema10_dig_r",
        "ema10_diff_r", "ema10_lhb_r", "ema5_rel_sp", "mig_20_60",
    ]
    for c in rk_cols:
        th[f"rk_{c}"] = th.groupby(["trade_date", "theme_layer"], sort=False)[c].rank(pct=True).fillna(0.5)

    th["daily_solid"] = (
        0.18 * th["rk_ema10_sov"]
        + 0.18 * th["rk_ema10_pc_solid"]
        + 0.14 * th["rk_ema10_dig_r"]
        + 0.20 * th["rk_ema10_diff_r"]
        + 0.14 * th["rk_ema10_lhb_r"]
        + 0.10 * th["rk_ema5_rel_sp"]
        + 0.06 * th["rk_mig_20_60"]
        + 0.08 * (th["eod_indep_waves_10d"].fillna(0) >= 2).astype(float)
        - 0.25 * (th["zsxq_quadrant"] == "Z_Q3_FakeNoise").astype(float)
        - 0.25 * (th["zsxq_quadrant"] == "Z_Q4_SpiralBreak").astype(float)
        - 0.15 * np.clip(th["ema10_rep"] - 1.12, 0.0, 1.0)
    )

    n_rows = len(th)
    energies = np.zeros(n_rows, dtype=np.float64)
    streaks = np.zeros(n_rows, dtype=np.int32)
    states = np.empty(n_rows, dtype=object)

    for _, idx_list in g.groups.items():
        idx_arr = np.array(list(idx_list), dtype=np.int32)
        ds = np.nan_to_num(th["daily_solid"].to_numpy()[idx_arr], nan=0.0)
        q3 = th["zsxq_quadrant"].to_numpy()[idx_arr] == "Z_Q3_FakeNoise"
        q4 = th["zsxq_quadrant"].to_numpy()[idx_arr] == "Z_Q4_SpiralBreak"
        brk = th["t2_spiral_break_alert"].fillna(0).to_numpy()[idx_arr] == 1
        cr20 = np.nan_to_num(th["cum_r_20d"].to_numpy()[idx_arr], nan=0.0)
        e, st = 0.0, 0
        for k, i_r in enumerate(idx_arr):
            if q4[k] or brk[k]:
                e = e * 0.65
                st = max(0, st - 2)
            elif q3[k]:
                e = e * 0.78
                st = max(0, st - 1)
            else:
                e = 0.85 * e + 0.15 * ds[k]
                st = (st + 1) if ds[k] >= 0.55 else max(0, st - 1)
            energies[i_r] = e
            streaks[i_r] = st
            if brk[k] or (cr20[k] >= 0.25 and q4[k]):
                states[i_r] = "OVERHEAT"
            elif st >= 5 and e >= 0.58:
                states[i_r] = "CONFIRMED"
            elif e >= 0.48 or st >= 2:
                states[i_r] = "SEED"
            else:
                states[i_r] = "IDLE"

    th["sm_energy"] = np.round(energies, 6).astype(np.float32)
    th["sm_streak"] = streaks.astype(np.int16)
    th["sm_state"] = states
    th["sm_early_score"] = np.round(
        energies
        + 0.05 * np.minimum(streaks, 10) / 10.0
        - 0.08 * np.clip((th["cum_r_20d"].fillna(0.0).to_numpy() - 0.15) / 0.15, 0.0, 1.0),
        6,
    ).astype(np.float32)
    return th


def build_theme_buyable_excess(hub: dict[str, Any], th: pd.DataFrame) -> dict[tuple[str, str], dict[int, np.ndarray]]:
    """Compute strictly tradable T+1 open -> T+h close (30bps, vs CSI300) equal-weight basket excess."""
    T, N = hub["T"], hub["N"]
    buy, ao, ac_ff = hub["buyable"], hub["ao"], hub["ac_ff"]
    c3_o, c3_c = hub["c300_o"], hub["c300_c"]

    stk_ex: dict[int, np.ndarray] = {}
    for h in (20, 40):
        mat = np.full((T, N), np.nan, dtype=np.float32)
        for t in range(T - h):
            et, xt = t + 1, t + h
            if not (np.isfinite(c3_o[et]) and np.isfinite(c3_c[xt])):
                continue
            ok = buy[et] & np.isfinite(ao[et]) & (ao[et] > 0) & np.isfinite(ac_ff[xt]) & (ac_ff[xt] > 0)
            if ok.any():
                mat[t, ok] = ((ac_ff[xt, ok] / ao[et, ok] - 1.0 - fc.COST_BPS) - (c3_c[xt] / c3_o[et] - 1.0)).astype(np.float32)
        stk_ex[h] = mat

    out: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    for wi, wnm in enumerate(hub["sw2_list"]):
        mem = hub["stock_sw2"] == wi
        out[("SW2", wnm)] = {}
        for h in (20, 40):
            mok = mem & np.isfinite(stk_ex[h])
            cnt = mok.sum(axis=1)
            sv = np.where(mok, stk_ex[h], 0.0).sum(axis=1)
            out[("SW2", wnm)][h] = np.where(cnt >= 3, sv / np.maximum(cnt, 1), np.nan)
    for si, sid in enumerate(hub["sub_ids"]):
        mem = (hub["sub_mask"] & np.uint64(1 << si)) != 0
        out[("SUB_THEME", sid)] = {}
        for h in (20, 40):
            mok = mem & np.isfinite(stk_ex[h])
            cnt = mok.sum(axis=1)
            sv = np.where(mok, stk_ex[h], 0.0).sum(axis=1)
            out[("SUB_THEME", sid)][h] = np.where(cnt >= 3, sv / np.maximum(cnt, 1), np.nan)
    return out


def eval_bull_sector_catch(th: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate ex-post Top-15 real bull sectors (2025-07-01..2026-12-03) early-catch accuracy."""
    sub07 = th[(th["trade_date"] >= "2025-07-01") & (th["trade_date"] <= "2026-12-03")].sort_values(
        ["theme_layer", "theme_id", "trade_date"]
    )
    bull_rows = []
    for (lay, tid, tnm), g in sub07.groupby(["theme_layer", "theme_id", "theme_name"], sort=False):
        if float(g["n_const"].median()) < 5:
            continue
        dts = g["trade_date"].to_numpy()
        nav = np.cumprod(1.0 + g["theme_r1"].fillna(0.0).to_numpy(np.float64)) - 1.0
        pk_i = int(np.argmax(nav))
        c30_idx = np.flatnonzero(nav >= 0.30)
        c30_dt = str(dts[c30_idx[0]]) if len(c30_idx) > 0 else str(dts[pk_i])
        bull_rows.append({
            "theme_layer": lay, "theme_id": tid, "theme_name": tnm,
            "n_const_med": int(g["n_const"].median()),
            "end_ret_pct": round(float(nav[-1] * 100.0), 2),
            "peak_ret_pct": round(float(nav[pk_i] * 100.0), 2),
            "peak_date": str(dts[pk_i]),
            "cross30_date": c30_dt,
            "nav_series": dict(zip(dts, nav)),
        })
    df_b = pd.DataFrame(bull_rows)
    # Top 15 overall by peak_ret_pct (no layer bias, dedup only by exact theme_id)
    top15 = df_b.sort_values("peak_ret_pct", ascending=False).head(15).copy().reset_index(drop=True)

    # Compute daily Top-8 ranks within each layer and Top-8 combined
    th_elig = th[th["n_const"] >= 5].copy()
    th_elig["rk_in_layer_sm"] = th_elig.groupby(["trade_date", "theme_layer"])["sm_early_score"].rank(ascending=False, method="first")
    th_elig["rk_in_layer_raw"] = th_elig.groupby(["trade_date", "theme_layer"])["eod_raw_cnt"].rank(ascending=False, method="first")
    th_elig["rk_in_layer_t2m"] = th_elig.groupby(["trade_date", "theme_layer"])["t2_score_money"].rank(ascending=False, method="first")
    th_elig["rk_all_sm"] = th_elig.groupby("trade_date")["sm_early_score"].rank(ascending=False, method="first")

    cal_all = sorted(th["trade_date"].unique().tolist())
    d_idx = {d: i for i, d in enumerate(cal_all)}

    out_rows = []
    for r in top15.itertuples(index=False):
        sub_t = th_elig[(th_elig["theme_layer"] == r.theme_layer) & (th_elig["theme_id"] == r.theme_id)]
        in_w_layer = sub_t[sub_t["rk_in_layer_sm"] <= 8].sort_values("trade_date")
        in_w_post07 = in_w_layer[(in_w_layer["trade_date"] >= "2025-07-01") & (in_w_layer["trade_date"] <= r.cross30_date)]
        in_w_pre30 = in_w_layer[in_w_layer["trade_date"] <= r.cross30_date]
        in_w_prepk = in_w_layer[in_w_layer["trade_date"] <= r.peak_date]

        first_all = str(in_w_pre30["trade_date"].iloc[0]) if not in_w_pre30.empty else ""
        first_07 = str(in_w_post07["trade_date"].iloc[0]) if not in_w_post07.empty else ""
        gain_at_07 = round(float(r.nav_series.get(first_07, np.nan) * 100.0), 2) if first_07 else np.nan
        early_hit_lt30 = bool(first_all != "" and (first_all < "2025-07-01" or (np.isfinite(gain_at_07) and gain_at_07 < 30.0)))
        days_lt30_all = int((in_w_layer["trade_date"] < r.cross30_date).sum())
        days_lt30_post07 = int(((in_w_layer["trade_date"] >= "2025-07-01") & (in_w_layer["trade_date"] < r.cross30_date)).sum())
        naive_lt30_all = int(((sub_t["rk_in_layer_raw"] <= 8) & (sub_t["trade_date"] < r.cross30_date)).sum())
        t2m_lt30_all = int(((sub_t["rk_in_layer_t2m"] <= 8) & (sub_t["trade_date"] < r.cross30_date)).sum())
        lead_pk = (d_idx[r.peak_date] - d_idx[first_all]) if first_all else -1
        lead_30 = (d_idx[r.cross30_date] - d_idx[first_all]) if first_all else -1

        out_rows.append({
            "row_type": "BULL_TOP15_EARLY_CATCH",
            "theme_layer": r.theme_layer, "theme_id": r.theme_id, "theme_name": r.theme_name,
            "peak_ret_pct": r.peak_ret_pct, "end_ret_pct": r.end_ret_pct,
            "peak_date": r.peak_date, "cross30_date": r.cross30_date,
            "first_catch_date": first_all, "first_catch_post07": first_07,
            "gain_at_post07_catch_pct": gain_at_07,
            "early_hit_lt30": int(early_hit_lt30),
            "sm_days_lt30_all": days_lt30_all,
            "sm_days_lt30_post07": days_lt30_post07,
            "naive_days_lt30_all": naive_lt30_all,
            "t2m_days_lt30_all": t2m_lt30_all,
            "lead_days_to_30pct": int(lead_30),
            "lead_days_to_peak": int(lead_pk),
            "days_in_top8_before_peak": int(len(in_w_prepk)),
        })

    df_out = pd.DataFrame(out_rows)
    hits = int(df_out["early_hit_lt30"].sum())
    leads_pk = df_out.loc[df_out["lead_days_to_peak"] >= 0, "lead_days_to_peak"]
    leads_30 = df_out.loc[df_out["lead_days_to_30pct"] >= 0, "lead_days_to_30pct"]
    meta = {
        "n_top15_bull": len(df_out),
        "early_hit_lt30_cnt": hits,
        "early_hit_lt30_pct": round(hits / max(len(df_out), 1) * 100.0, 1),
        "sm_ge3d_lt30_all": int((df_out["sm_days_lt30_all"] >= 3).sum()),
        "sm_ge3d_lt30_post07": int((df_out["sm_days_lt30_post07"] >= 3).sum()),
        "naive_ge3d_lt30_all": int((df_out["naive_days_lt30_all"] >= 3).sum()),
        "t2m_ge3d_lt30_all": int((df_out["t2m_days_lt30_all"] >= 3).sum()),
        "mean_lead_days_to_peak": round(float(leads_pk.mean()), 1) if len(leads_pk) else 0.0,
        "mean_lead_days_to_30pct": round(float(leads_30.mean()), 1) if len(leads_30) else 0.0,
    }
    return df_out, meta


def eval_portfolio_returns(
    th: pd.DataFrame, baskets: dict[tuple[str, str], dict[int, np.ndarray]], d2i: dict[str, int],
) -> pd.DataFrame:
    """Evaluate 20d/40d tradable CSI300-excess returns across IS and OOS for daily Top-K watchlists."""
    th_el = th[(th["n_const"] >= 5) & (th["trade_date"] >= "2025-03-03")].copy()
    th_el["ti"] = th_el["trade_date"].map(d2i).fillna(-1).to_numpy(np.int32)
    th_el = th_el[th_el["ti"] >= 0].reset_index(drop=True)

    for h in (20, 40):
        arr = np.full(len(th_el), np.nan, dtype=np.float64)
        lays = th_el["theme_layer"].to_numpy()
        tids = th_el["theme_id"].to_numpy()
        tis = th_el["ti"].to_numpy()
        for idx in range(len(th_el)):
            bk = baskets.get((lays[idx], tids[idx]))
            if bk is not None:
                arr[idx] = bk[h][tis[idx]]
        th_el[f"trad_ex{h}"] = arr

    rows = []
    configs = [
        ("SW2", "Naive_RawCnt_Top8", "eod_raw_cnt", 8),
        ("SW2", "Pure_T2_Money_Top8", "t2_score_money", 8),
        ("SW2", "Solid_SM_Top8", "sm_early_score", 8),
        ("SW2", "Solid_SM_Top5", "sm_early_score", 5),
        ("SUB_THEME", "Naive_RawCnt_Top8", "eod_raw_cnt", 8),
        ("SUB_THEME", "Pure_T2_Money_Top8", "t2_score_money", 8),
        ("SUB_THEME", "Solid_SM_Top8", "sm_early_score", 8),
        ("SUB_THEME", "Solid_SM_Top5", "sm_early_score", 5),
        ("ALL_191", "Naive_RawCnt_Top8", "eod_raw_cnt", 8),
        ("ALL_191", "Pure_T2_Money_Top8", "t2_score_money", 8),
        ("ALL_191", "Solid_SM_Top8", "sm_early_score", 8),
        ("ALL_191", "Solid_SM_Top5", "sm_early_score", 5),
    ]
    for lay, m_nm, col, topk in configs:
        sub = th_el if lay == "ALL_191" else th_el[th_el["theme_layer"] == lay]
        top_df = sub.sort_values(["trade_date", col], ascending=[True, False]).groupby("trade_date", sort=False).head(topk)
        for sp_nm, lo, hi in [("IS", fc.IS_LO, fc.IS_HI), ("OOS", fc.OOS_LO, fc.OOS_HI)]:
            sp_d = top_df[(top_df["trade_date"] >= lo) & (top_df["trade_date"] <= hi)]
            d20 = sp_d.groupby("trade_date")["trad_ex20"].mean().dropna()
            d40 = sp_d.groupby("trade_date")["trad_ex40"].mean().dropna()
            rows.append({
                "row_type": "PORTFOLIO_EXCESS",
                "layer": lay, "method": m_nm, "top_k": topk, "split": sp_nm,
                "n_days_20d": int(len(d20)),
                "ex20_mean_pct": round(float(d20.mean() * 100.0), 3) if len(d20) else np.nan,
                "ex20_wr_pct": round(float((d20 > 0).mean() * 100.0), 1) if len(d20) else np.nan,
                "n_days_40d": int(len(d40)),
                "ex40_mean_pct": round(float(d40.mean() * 100.0), 3) if len(d40) else np.nan,
                "ex40_wr_pct": round(float((d40 > 0).mean() * 100.0), 1) if len(d40) else np.nan,
            })
    return pd.DataFrame(rows)


def run_step1(cutoff: str = "2026-12-03", save_outputs: bool = True) -> dict[str, Any]:
    t0 = time.time()
    th_raw = fc.load_theme_panel(cutoff)
    th = compute_sector_state_machine(th_raw)
    tag = cutoff.replace("-", "")
    wl_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
        "zsxq_quadrant", "t2_score_money", "score_track4_reflex",
        "eod_all_z60", "eod_digit_ratio", "eod_price_hike_cnt", "eod_order_cat_cnt",
        "eod_indep_waves_10d", "daily_solid", "sm_energy", "sm_streak", "sm_state", "sm_early_score",
        "cum_r_20d", "cum_r_60d", "mig_20_60",
    ]
    th[wl_cols].to_parquet(fc.CACHE_DIR / f"bull_sector_state_{tag}.parquet", index=False, compression="zstd")

    if not save_outputs:
        return {"rows": len(th), "elapsed": round(time.time() - t0, 2)}

    hub = fc.load_stock_hub(cutoff, lo_date="2025-01-02")
    baskets = build_theme_buyable_excess(hub, th)
    df_catch, catch_meta = eval_bull_sector_catch(th)
    df_port = eval_portfolio_returns(th, baskets, hub["d2i"])

    df_all = pd.concat([df_catch, df_port], ignore_index=True)
    df_all.to_csv(WORK_DIR / "bull_sector_early_catch.csv", index=False)
    return {
        "catch_meta": catch_meta,
        "top15_df": df_catch.to_dict("records"),
        "portfolio_df": df_port.to_dict("records"),
        "elapsed": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-03")
    args = ap.parse_args()
    res = run_step1(args.cutoff, save_outputs=True)
    print("=== TASK 1 CATCH META ===", json.dumps(res["catch_meta"], ensure_ascii=False))
    print("\n=== TOP 15 BULL SECTORS EARLY CATCH ===")
    print(pd.DataFrame(res["top15_df"])[[
        "theme_layer", "theme_name", "peak_ret_pct", "end_ret_pct",
        "first_catch_date", "gain_at_post07_catch_pct", "early_hit_lt30", "lead_days_to_30pct", "lead_days_to_peak"
    ]].to_string(index=False))
    print("\n=== PORTFOLIO EXCESS RETURNS (20D / 40D VS CSI300, 30BPS, EXCL YIZI) ===")
    print(pd.DataFrame(res["portfolio_df"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
