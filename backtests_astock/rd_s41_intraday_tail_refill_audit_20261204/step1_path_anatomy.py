#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_path_anatomy.py — Strictly causal 5m intraday path anatomy & entry-window audit (2025 DEV vs 2026 OOS)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
I5M_DIR = SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204"
Z5M_DIR = SIM / "backtests_astock/rd_zsxq_intraday_5m_scoring_20261204"

for _p in (YF_DIR, U31_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _yf_data_lib as ydl  # noqa: E402
import _u31_scorers as sc31  # noqa: E402

DEV_HI = "2025-12-31"
OOS_LO = "2026-01-01"


def _build_truth_lookup() -> tuple[dict[str, tuple], dict[tuple[str, str], tuple], dict[str, int]]:
    dt_pq = pd.read_parquet(Z5M_DIR / "_cache/daily_truth_2025_2026.parquet")
    dt_pq["c6"] = dt_pq["c6"].astype(str).str.zfill(6)
    dt_pq["dt"] = dt_pq["dt"].astype(str).str[:10]
    dt_pq = dt_pq.sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    dts_all = sorted(dt_pq["dt"].unique().tolist())
    d2idx_g = {d: i for i, d in enumerate(dts_all)}

    by_c: dict[str, tuple] = {}
    tmap: dict[tuple[str, str], tuple] = {}
    for c6, grp in dt_pq.groupby("c6", sort=False):
        ds = grp["dt"].tolist()
        by_c[c6] = (
            ds, {d: i for i, d in enumerate(ds)},
            grp["adj_c"].to_numpy(np.float64),
            grp["adj_open"].to_numpy(np.float64),
            grp["adjf"].to_numpy(np.float64),
            grp["is_dt_exact"].fillna(False).to_numpy(bool),
            grp["is_zt"].fillna(False).to_numpy(bool),
            grp["is_20cm"].fillna(False).to_numpy(bool),
        )
        for r in grp.itertuples(index=False):
            tmap[(c6, r.dt)] = (float(r.open), float(r.close), float(r.adjf), float(r.pre_c), bool(r.is_20cm))
    return by_c, tmap, d2idx_g


def _bars_to_map(df: pd.DataFrame, dcol: str) -> dict[tuple[str, str], np.ndarray]:
    df = df.copy()
    df["c6"] = df["c6"].astype(str).str.zfill(6)
    df[dcol] = df[dcol].astype(str).str[:10]
    df.sort_values(["c6", dcol, "hhmm_int"], inplace=True)
    mp: dict[tuple[str, str], np.ndarray] = {}
    for (c6, dt), grp in df.groupby(["c6", dcol], sort=False):
        arr = grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)
        if len(arr) >= 12:
            mp[(c6, dt)] = arr
    return mp


def _eval_checkpoint(
    arr: np.ndarray,
    d_open: float,
    pre_c: float,
    d_adjf: float,
    is_20cm: bool,
    cp_hhmm: int,
    c_pack: tuple,
    dt: str,
    d2idx_g: dict[str, int],
) -> dict[str, Any] | None:
    if d_open <= 0 or pre_c <= 0 or not np.isfinite(d_open) or not np.isfinite(pre_c):
        return None
    if arr[0, 1] > 0 and abs(arr[0, 1] / d_open - 1.0) > 0.02:
        sc = d_open / arr[0, 1]
        arr = arr.copy()
        arr[:, 1:5] *= sc
        arr[:, 6] *= sc

    hh = arr[:, 0].astype(int)
    closed = arr[hh <= cp_hhmm]
    nxt_idx = np.where(hh > cp_hhmm)[0]
    if len(closed) < 4 or len(nxt_idx) == 0:
        return None
    bi = int(nxt_idx[0])
    buy_open = float(arr[bi, 1])
    buy_low = float(arr[bi, 3])
    buy_close = float(arr[bi, 4])
    if buy_open <= 0:
        return None

    lim_mult = 1.20 if is_20cm else 1.10
    zt_px = np.floor(pre_c * lim_mult * 100.0 + 0.5) / 100.0
    close_now = float(closed[-1, 4])
    if close_now >= zt_px - 0.011 or buy_open >= zt_px - 0.011 or (buy_low >= zt_px - 0.011 and buy_close >= zt_px - 0.011):
        return None

    high_sofar = float(np.max(closed[:, 2]))
    low_sofar = float(np.min(closed[:, 3]))
    cum_vol = float(np.sum(closed[:, 5]))
    cum_amt = float(np.sum(closed[:, 6]))
    vwap_now = (cum_amt / cum_vol) if cum_vol > 0 else close_now

    open_ret = d_open / pre_c - 1.0
    ret_now = close_now / pre_c - 1.0
    dist_vwap = (close_now - vwap_now) / max(vwap_now, 1e-6)
    day_pos = (close_now - low_sofar) / max(high_sofar - low_sofar, 0.005)
    touched_zt_broke = (high_sofar >= zt_px - 0.011) and (close_now < zt_px - 0.011)

    # Running VWAP & midday features
    c_vols = np.cumsum(closed[:, 5])
    c_amts = np.cumsum(closed[:, 6])
    vwaps = np.where(c_vols > 0, c_amts / np.maximum(c_vols, 1e-9), closed[:, 4])
    dist_vwaps = (closed[:, 4] - vwaps) / np.maximum(vwaps, 1e-6)
    chh = closed[:, 0].astype(int)

    am_mask = chh <= 1130
    close_1130 = float(closed[am_mask][-1, 4]) if np.any(am_mask) else close_now
    ret_1130 = close_1130 / pre_c - 1.0
    max_ret_am = float(np.max(closed[am_mask, 2]) / pre_c - 1.0) if np.any(am_mask) else ret_now
    mid_mask = (chh >= 1030) & (chh <= 1345)
    min_dist_vwap_mid = float(np.min(dist_vwaps[mid_mask])) if np.any(mid_mask) else dist_vwap
    m1430 = chh <= 1430
    close_1430 = float(closed[m1430][-1, 4]) if np.any(m1430) else close_now
    ret_1430 = close_1430 / pre_c - 1.0
    tail_spike = ret_now - ret_1430

    # Classify path archetype strictly causally
    if touched_zt_broke:
        arch = "HitZT_Broke"
    elif open_ret >= 0.02 and dist_vwap < -0.005:
        arch = "HighOpen_FadeBelowVWAP"
    elif cp_hhmm == 1445 and tail_spike >= 0.020 and ret_1430 < 0.03:
        arch = "Tail_Spike_1430_1445"
    elif cp_hhmm >= 1400 and max_ret_am >= 0.02 and min_dist_vwap_mid <= 0.003 and dist_vwap >= 0.003 and close_now > close_1130:
        arch = "Pullback_VWAP_Lift"
    elif cp_hhmm >= 1400 and ret_1130 >= 0.02 and dist_vwap >= 0.0 and (ret_now - ret_1130) >= -0.015 and day_pos >= 0.55:
        arch = "Afternoon_Steady_Hold"
    elif open_ret < 0.02 and dist_vwap >= 0.0 and ret_now >= open_ret + 0.01 and day_pos >= 0.60:
        arch = "LowFlat_ClimbAboveVWAP"
    elif dist_vwap < 0.0 and ret_now < 0.0:
        arch = "AllDay_Weak_BelowVWAP"
    else:
        arch = "Other_Mixed"

    # Compute causal T+1 close return (with limit-down deferment)
    ds, d2i, acs, _, _, dts_f, _, _ = c_pack
    idx_t = d2i.get(dt)
    if idx_t is None or idx_t + 1 >= len(ds):
        return None
    g_t = d2idx_g.get(dt, -1)
    ei = idx_t + 1
    if g_t < 0 or (d2idx_g.get(ds[ei], -1) - g_t) > 6:
        return None
    while ei + 1 < len(ds) and dts_f[ei]:
        ei += 1
    buy_ao = buy_open * d_adjf
    gross_ret = float(acs[ei] / buy_ao - 1.0)
    net30 = (1.0 + gross_ret) * (1.0 - 0.0030) - 1.0
    net80 = (1.0 + gross_ret) * (1.0 - 0.0080) - 1.0

    return {
        "dt": dt, "epoch": "DEV_2025" if dt <= DEV_HI else "OOS_2026",
        "cp_hhmm": cp_hhmm, "buy_hhmm": int(arr[bi, 0]),
        "arch": arch, "open_ret": open_ret, "ret_now": ret_now,
        "dist_vwap": dist_vwap, "day_pos": day_pos,
        "net30": net30, "net80": net80,
    }


def _summarize_group(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "wr30": 0.0, "m30": 0.0, "m80": 0.0, "ex3_30": 0.0, "big_loss": 0.0}
    a30 = df["net30"].to_numpy(float)
    a80 = df["net80"].to_numpy(float)
    s30 = np.sort(a30)
    ex3 = float(np.mean(s30[:-3]) * 100.0) if len(s30) > 3 else float(np.mean(a30) * 100.0)
    return {
        "n": int(len(df)),
        "wr30": round(float(np.mean(a30 > 0) * 100.0), 1),
        "m30": round(float(np.mean(a30) * 100.0), 2),
        "m80": round(float(np.mean(a80) * 100.0), 2),
        "ex3_30": round(ex3, 2),
        "big_loss": round(float(np.mean(a30 <= -0.05) * 100.0), 1),
    }


def main() -> None:
    print("[Step1] Loading truth & 5m bars...", flush=True)
    by_c, tmap, d2idx_g = _build_truth_lookup()

    p5_v15 = pd.read_parquet(SIM / "data/cand_5m_bars_v15_complete.parquet")
    p5_v15 = p5_v15[p5_v15["date"] >= "2025-02-13"].copy()
    v15_map = _bars_to_map(p5_v15, "date")

    p5_20 = pd.read_parquet(I5M_DIR / "_cache/intraday_5m_20cm_full.parquet")
    b20_map = _bars_to_map(p5_20, "dt")

    # Tag subsets from ra_full & u_full
    assets = ydl.load_all_assets()
    c_v22 = assets["ra_full"]["c_v22"]
    ut_df = assets["ra_full"]["vp_v232"]["pools_by_fee"]["030"]["ut_df"]
    ut_pairs = set(zip(ut_df["code6"].astype(str).str.zfill(6), ut_df["buy_date"].astype(str).str[:10]))
    s4_morn_pairs: set[tuple[str, str]] = set()
    for sk in ("3to4", "high", "2to3", "1to2"):
        sub = c_v22["pools_ext"][sk]
        sub = sub[sub["buy_date"] >= "2025-02-13"]
        cc = "code6" if "code6" in sub.columns else ("code" if "code" in sub.columns else "c6")
        s4_morn_pairs |= set(zip(sub[cc].astype(str).str.zfill(6), sub["buy_date"].astype(str).str[:10]))

    uf = assets["u_full"]
    ns = sc31.compute_dev_norm_stats(uf)
    u_morn = sc31.build_unified_candidates(uf, ns, {"thr_uni": 70.0}, ydl.FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True)
    u_morn_pairs = set(zip(u_morn[u_morn["leg"] != "L3_Intraday5m"]["c6"].astype(str).str.zfill(6),
                           u_morn[u_morn["leg"] != "L3_Intraday5m"]["dt"].astype(str).str[:10]))
    l1_pairs = set(zip(uf["l1"]["c6"].astype(str).str.zfill(6), uf["l1"]["dt"].astype(str).str[:10]))
    l2_pairs = set(zip(uf["l2_all"]["c6"].astype(str).str.zfill(6), uf["l2_all"]["dt"].astype(str).str[:10]))

    # Evaluate 10cm pool
    rows_all = []
    for (c6, dt), arr in v15_map.items():
        ti = tmap.get((c6, dt))
        cp = by_c.get(c6)
        if ti is None or cp is None:
            continue
        d_open, _, d_adjf, pre_c, is20 = ti
        if is20:
            continue
        tag = "10cm_ut_unfilled" if (c6, dt) in ut_pairs else ("10cm_s4_pool_ext" if (c6, dt) in s4_morn_pairs else "10cm_raw_cand")
        for cp_hh in (1125, 1400, 1445):
            res = _eval_checkpoint(arr, d_open, pre_c, d_adjf, False, cp_hh, cp, dt, d2idx_g)
            if res is not None:
                res["board"] = "10cm"
                res["pool_tag"] = tag
                res["c6"] = c6
                rows_all.append(res)

    # Evaluate 20cm pool
    for (c6, dt), arr in b20_map.items():
        ti = tmap.get((c6, dt))
        cp = by_c.get(c6)
        if ti is None or cp is None:
            continue
        d_open, _, d_adjf, pre_c, is20 = ti
        if not is20:
            continue
        if (c6, dt) in u_morn_pairs:
            tag = "20cm_morn_pass70"
        elif (c6, dt) in l2_pairs:
            tag = "20cm_l2_all"
        elif (c6, dt) in l1_pairs:
            tag = "20cm_l1_lowopen"
        else:
            tag = "20cm_zsxq_pre36"
        for cp_hh in (1125, 1400, 1445):
            res = _eval_checkpoint(arr, d_open, pre_c, d_adjf, True, cp_hh, cp, dt, d2idx_g)
            if res is not None:
                res["board"] = "20cm"
                res["pool_tag"] = tag
                res["c6"] = c6
                rows_all.append(res)

    df_res = pd.DataFrame(rows_all)
    df_res.to_parquet(OUT_DIR / "_cache/path_anatomy_raw.parquet", index=False)

    # Aggregate anatomy table
    anat_rows = []
    for board in ("10cm", "20cm"):
        for cp_hh in (1125, 1400, 1445):
            sub_b = df_res[(df_res["board"] == board) & (df_res["cp_hhmm"] == cp_hh)]
            for arch in sorted(sub_b["arch"].unique()):
                sub_a = sub_b[sub_b["arch"] == arch]
                s_dev = _summarize_group(sub_a[sub_a["epoch"] == "DEV_2025"])
                s_oos = _summarize_group(sub_a[sub_a["epoch"] == "OOS_2026"])
                anat_rows.append({
                    "board": board, "cp_hhmm": cp_hh, "arch": arch,
                    **{f"dev_{k}": v for k, v in s_dev.items()},
                    **{f"oos_{k}": v for k, v in s_oos.items()},
                })
    # Also 10cm S4/unfilled subset & 20cm morning-candidate subset
    for sub_label, mask in [
        ("10cm_S4_MissedOrRaw", (df_res["board"] == "10cm") & (df_res["pool_tag"].isin(["10cm_ut_unfilled", "10cm_s4_pool_ext"]))),
        ("20cm_MornCand_L1L2", (df_res["board"] == "20cm") & (df_res["pool_tag"].isin(["20cm_morn_pass70", "20cm_l2_all", "20cm_l1_lowopen"]))),
    ]:
        sub_b = df_res[mask & (df_res["cp_hhmm"] == 1400)]
        for arch in sorted(sub_b["arch"].unique()):
            sub_a = sub_b[sub_b["arch"] == arch]
            s_dev = _summarize_group(sub_a[sub_a["epoch"] == "DEV_2025"])
            s_oos = _summarize_group(sub_a[sub_a["epoch"] == "OOS_2026"])
            anat_rows.append({
                "board": sub_label, "cp_hhmm": 1400, "arch": arch,
                **{f"dev_{k}": v for k, v in s_dev.items()},
                **{f"oos_{k}": v for k, v in s_oos.items()},
            })

    anat_df = pd.DataFrame(anat_rows)
    anat_df.to_csv(OUT_DIR / "intraday_path_anatomy.csv", index=False)
    print("\n=== PATH ANATOMY (1125, 1400 & 1445) ===")
    for _, r in anat_df.iterrows():
        print(
            f"{r['board']:18s} {int(r['cp_hhmm']):4d} {r['arch']:24s} | "
            f"DEV n={int(r['dev_n']):4d} wr={r['dev_wr30']:5.1f}% m30={r['dev_m30']:6.2f}% bl={r['dev_big_loss']:4.1f}% | "
            f"OOS n={int(r['oos_n']):4d} wr={r['oos_wr30']:5.1f}% m30={r['oos_m30']:6.2f}% m80={r['oos_m80']:6.2f}% ex3={r['oos_ex3_30']:6.2f}% bl={r['oos_big_loss']:4.1f}%"
        )

    # Part B: L3_Intraday5m window breakdown (1125 vs 1400 vs 1445)
    print("\n=== L3_Intraday5m WINDOW BREAKDOWN (T+1 & ZTRide, score_uni >= 70) ===")
    l3_all = sc31.build_unified_candidates(uf, ns, {"thr_uni": 70.0}, ydl.FINAL_4_ACT, "v11_4b_hybrid", "fifo_all", True, return_all_scored=True)
    l3_all = l3_all[l3_all["leg"] == "L3_Intraday5m"].copy()
    l3_p70 = l3_all[l3_all["score"] >= 70.0].copy()
    l3_p70["epoch"] = np.where(l3_p70["dt"] <= DEV_HI, "DEV_2025", "OOS_2026")
    l3_p70["win"] = np.where(l3_p70["hhmm"] <= 1125, "W1_<=1125",
                    np.where(l3_p70["hhmm"] <= 1405, "W2_1130..1405", "W3_1410..1455"))
    for w in ("W1_<=1125", "W2_1130..1405", "W3_1410..1455"):
        sub = l3_p70[l3_p70["win"] == w]
        for ep in ("DEV_2025", "OOS_2026"):
            se = sub[sub["epoch"] == ep].copy()
            r30 = (1.0 + se["ret_gross"].to_numpy(float)) * (1.0 - 0.0030) - 1.0
            r80 = (1.0 + se["ret_gross"].to_numpy(float)) * (1.0 - 0.0080) - 1.0
            sr = np.sort(r30)
            ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else float(np.mean(r30) * 100.0)
            # Also daily top1 EW
            top1 = se.sort_values(["dt", "score", "tie_bps"], ascending=[True, False, False]).drop_duplicates("dt", keep="first")
            t30 = (1.0 + top1["ret_gross"].to_numpy(float)) * (1.0 - 0.0030) - 1.0
            print(
                f"  L3 {w:14s} {ep}: raw_n={len(se):4d} wr={np.mean(r30>0)*100:5.1f}% m30={np.mean(r30)*100:5.2f}% m80={np.mean(r80)*100:5.2f}% ex3={ex3:5.2f}% bl(-5%)={np.mean(r30<=-0.05)*100:4.1f}% | "
                f"daily_top1 n={len(top1):3d} m30={np.mean(t30)*100:5.2f}%"
            )


if __name__ == "__main__":
    main()
