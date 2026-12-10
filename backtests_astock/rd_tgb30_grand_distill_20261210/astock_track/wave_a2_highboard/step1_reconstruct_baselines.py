#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_reconstruct_baselines.py — Reconstruct exact PIT baselines (2021-01-04..2026-12-09) for s_5ban, s_high, s_abn12."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
MAR = SIM / "backtests_astock/rd_s44_marathon_20261209"
OUT_DIR = SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/astock_track/wave_a2_highboard"

for _p in (
    SIM / "scripts",
    MAR / "wave5b_forward_mirror_audit",
    MAR / "wave3b_tier0_and_new_kol_ideas",
    MAR / "wave2c_high_special_ablation_merge",
    MAR / "wave1c_abn_and_s4_refine",
    SIM / "backtests_astock/rd_high_dragon_playbooks_20261209",
    SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209",
    SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _fm_pit_audit as fpa  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import dual_core_temp_radar as dctr  # noqa: E402
import step1b_extract_tier0 as st0  # noqa: E402
import step1_shigh_ablation as s1sh  # noqa: E402
import step4_family_merge_and_dual_s43 as s4m  # noqa: E402

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
S44_IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
CACHE_BASES = OUT_DIR / "_cache_baselines.pkl"


def load_cal_and_hs300() -> tuple[list[str], dict[str, float]]:
    raw_idx = json.loads(S44_IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    hs_map = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw_idx.items()}
    cal = sorted(d for d in hs_map.keys() if "2021-01-04" <= d <= "2026-12-09")
    return cal, hs_map


def extract_5ban_full_2021_20261209(zdjk_fn: Any) -> pd.DataFrame:
    """Extract all 10cm 5-board+ candidates from SFC_PQ through 2026-12-09 with exact DEV95+Day4 exits."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "open", "high", "close", "adj_close", "qfq_factor",
        "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "lock_top10_pct",
        "is_zt", "is_yizi", "is_dt", "streak", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)

    # Exact SH+SZ turnover (excl. BJ/ETF) matching compute_mkt_amt_t1
    shsz = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])]
    mkt_t_map = (shsz.groupby("date")["amt_yi"].sum() / 10000.0).to_dict()

    sub = sfc[sfc["mkt"].isin(["SH10", "SZ10"])].copy()
    c5_codes = sub.loc[(sub["date"] >= "2021-01-01") & (sub["streak"] >= 5) & (~sub["is_st"]), "code6"].unique()
    sub = sub[sub["code6"].isin(c5_codes)]
    idx_maps = dctr._load_indices()
    resets_map = dctr._load_severe_resets("2026-12-09")

    rows: list[dict[str, Any]] = []
    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates, names, mkts = g["date"].to_numpy(), g["name"].to_numpy(), g["mkt"].to_numpy()
        opens, highs, closes = g["open"].to_numpy(float), g["high"].to_numpy(float), g["close"].to_numpy(float)
        adj_c, qfs, open_rets = g["adj_close"].to_numpy(float), g["qfq_factor"].to_numpy(float), g["open_ret"].to_numpy(float)
        amts, rfm = g["amt_yi"].to_numpy(float), g["real_free_mcap_yi"].to_numpy(float)
        t_nom = g["turn_pct"].to_numpy(float)
        is_st, is_zt, is_yz, is_dt = g["is_st"].to_numpy(bool), g["is_zt"].to_numpy(bool), g["is_yizi"].to_numpy(bool), g["is_dt"].to_numpy(bool)
        streaks = g["streak"].to_numpy(np.int32)
        risk10, let10, halt10 = g["reg_risk_10d"].to_numpy(np.int32), g["reg_letter_10d"].to_numpy(np.int32), g["halt_10d"].to_numpy(np.int32)
        zdjk = g["zdjk_active"].to_numpy(bool)
        ex_short = "SH" if mkts[0] == "SH10" else "SZ"
        idx_m = idx_maps.get("sh000002" if ex_short == "SH" else "sz399107", {})
        r_dates = resets_map.get(c6, [])

        i = 0
        while i < n:
            if streaks[i] == 5 and (not is_st[i]):
                j = i + 1
                entry_idx = sig_idx = None
                while j < n:
                    if is_st[j]:
                        break
                    if (not is_yz[j]) and np.isfinite(open_rets[j]) and (open_rets[j] <= 0.055 + 1e-8) and opens[j] > 0:
                        entry_idx, sig_idx = j, j - 1
                        break
                    if is_zt[j]:
                        j += 1
                    else:
                        break
                end_walk = entry_idx if entry_idx is not None else j
                while end_walk < n and streaks[end_walk] >= 5:
                    end_walk += 1
                if entry_idx is not None and sig_idx is not None:
                    e_adj = float(opens[entry_idx] / dctr._safe_qfq(qfs[entry_idx]))
                    hit = None
                    for k in range(entry_idx + 1, min(n, entry_idx + 4)):
                        p95 = dctr._calc_95_line(dates, closes, qfs, k, idx_m, r_dates, frozen_idx=k - 1)
                        if p95 is not None and highs[k] >= p95 + 0.01 - 1e-6:
                            fill_raw = max(opens[k], p95 + 0.01)
                            hit = (fill_raw / dctr._safe_qfq(qfs[k]), k, str(dates[k]), f"Day{k - entry_idx + 1}_DEV95")
                            break
                    if hit is None and entry_idx + 3 < n:
                        r4_i = entry_idx + 3
                        if not is_dt[r4_i]:
                            hit = (float(adj_c[r4_i]), r4_i, str(dates[r4_i]), "Day4_Close")
                        else:
                            for k_def in range(r4_i + 1, n):
                                if not (np.isfinite(adj_c[k_def - 1]) and np.isfinite(opens[k_def]) and opens[k_def] > 0):
                                    continue
                                dt_px = np.floor(adj_c[k_def - 1] * dctr._safe_qfq(qfs[k_def]) * 0.90 * 100.0 + 0.5) / 100.0
                                is_yz_dt = is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (not np.isfinite(highs[k_def]) or highs[k_def] <= dt_px + 0.011)
                                if not is_yz_dt:
                                    hit = (float(opens[k_def] / dctr._safe_qfq(qfs[k_def])), k_def, str(dates[k_def]), "dt_defer_open")
                                    break
                    x_idx = hit[1] if hit else (n - 1)
                    ex_px = hit[0] if hit else float(adj_c[-1])
                    net_030 = (ex_px / e_adj) * (1.0 - 0.0030) - 1.0 if e_adj > 0 else np.nan
                    net_080 = (ex_px / e_adj) * (1.0 - 0.0080) - 1.0 if e_adj > 0 else np.nan
                    segs30 = st0._build_5b_mtm(dates, adj_c, entry_idx, x_idx, e_adj, ex_px, 0.0030)
                    segs80 = st0._build_5b_mtm(dates, adj_c, entry_idx, x_idx, e_adj, ex_px, 0.0080)
                    lo5 = max(0, i - 4)
                    yz5 = is_yz[lo5 : i + 1]
                    sd_s, bd_s = str(dates[sig_idx])[:10], str(dates[entry_idx])[:10]
                    zd_strict = bool(zdjk_fn(sd_s, bd_s, c6))
                    reg_flag = int(dctr._reg_veto_row(int(risk10[sig_idx]), int(let10[sig_idx]), int(halt10[sig_idx]), zd_strict or bool(zdjk[sig_idx] and sd_s >= "2026-10-19")))
                    rt_val = (amts[sig_idx] / rfm[sig_idx] * 100.0) if (np.isfinite(rfm[sig_idx]) and rfm[sig_idx] > 0) else t_nom[sig_idx]
                    rows.append({
                        "sid": "s_5ban", "code6": c6, "name": str(names[sig_idx]), "mkt": ex_short,
                        "sig_date": sd_s, "buy_date": bd_s, "buy_hhmm": 925,
                        "exit_date": str(dates[x_idx])[:10],
                        "exit_hhmm": 925 if (hit and ("DEV95" in hit[3] or "defer" in hit[3])) else 1500,
                        "exit_reason": hit[3] if hit else "Pending_MTM", "is_settled": hit is not None,
                        "score": float(streaks[sig_idx]), "tie_amt_bps": float(amts[sig_idx]),
                        "yizi_cnt_5b": int(yz5.sum()), "entry_gap_pct": round(float(open_rets[entry_idx] * 100.0), 2),
                        "real_turn_sig": round(float(rt_val), 2), "reg_any_flag": reg_flag,
                        "zdjk_strict": zd_strict, "mkt_t": float(mkt_t_map.get(sd_s, 0.0)),
                        "is_untrig": False, "net_ret_030": float(net_030), "net_ret_080": float(net_080),
                        "mtm_030": segs30, "mtm_080": segs80,
                    })
                i = max(i + 1, end_walk)
            else:
                i += 1

    df5 = pd.DataFrame(rows).sort_values(["buy_date", "tie_amt_bps", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    abn = w1c.compute_pit_abn_for_pairs(list(zip(df5["sig_date"], df5["code6"])))
    df5 = df5.merge(abn, on=["sig_date", "code6"], how="left")

    # Causal SZ switch (both 5Y continuous & 2026-only reset matching step1b_extract_tier0)
    def _calc_sw(lo_dt: str, mask_s: pd.Series) -> list[bool]:
        hist: list[tuple[str, float, int]] = []
        out = []
        for idx, r in df5.iterrows():
            bdt = r["buy_date"]
            if bdt < lo_dt or (not bool(mask_s.loc[idx])):
                out.append(False)
                continue
            settled = [x for x in sorted(hist, key=lambda x: x[0]) if x[0] < bdt]
            sub_m = settled[-3:]
            if len(sub_m) < 2:
                on = False
            else:
                reg_c = sum(x[2] for x in sub_m)
                l2 = sub_m[-2:]
                loss2 = all(x[1] < 0 for x in l2)
                loss3 = len(sub_m) == 3 and sum(1 for x in sub_m if x[1] > 0) <= 1 and float(np.mean([x[1] for x in sub_m])) < 0
                on = not (reg_c >= 2 or loss2 or loss3)
            out.append(bool(on))
            if bool(r["is_settled"]):
                hist.append((r["exit_date"], float(r["net_ret_030"]), int(r["reg_any_flag"])))
        return out

    df5["sw_5y"] = _calc_sw("2021-01-01", df5["mkt"] == "SZ")
    df5["sw_26"] = _calc_sw("2026-01-01", df5["mkt"] == "SZ")
    return df5


def build_shigh_pools(zdjk_fn: Any) -> dict[str, pd.DataFrame]:
    """Load shigh_119_sim.pkl and construct exact active S4.4 (CB=True, A1..A4) and pre-CB/wide pools."""
    hv_sim = pickle.load(open(MAR / "wave2c_high_special_ablation_merge/_cache/shigh_119_sim.pkl", "rb"))
    # Strict causal zdjk check
    hv_sim = hv_sim.copy()
    hv_sim["zdjk_strict"] = [
        bool(zdjk_fn(str(r.sig_date)[:10], str(r.buy_date)[:10], str(r.code6).zfill(6)))
        for r in hv_sim.itertuples(index=False)
    ]
    hv_sim["zdjk_active"] = hv_sim["zdjk_strict"]

    def _fmt(sel: pd.DataFrame) -> pd.DataFrame:
        out = sel.copy()
        out["sid"] = "s_high"
        out["sig_date"] = out["sig_date"].astype(str).str[:10]
        out["buy_date"] = out["buy_date"].astype(str).str[:10]
        out["exit_date"] = out["exit_date"].astype(str).str[:10]
        out["code6"] = out["code6"].astype(str).str.zfill(6)
        return out.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)

    # 1. Exact S4.4 Active: V5.1 >= 88 + V23.1 vetoes + A1..A4 + CB=True
    sel_a34 = s1sh.make_shigh_records(hv_sim, use_a3_a4=True)
    sel_cb = s4m.build_shigh_cb_matched(hv_sim, pd.DataFrame(), use_a3_a4=True)
    # 2. Pre-A3/A4 (matching wave2c CB=True before W1_RULES)
    sel_pre_a34_cb = s4m.build_shigh_cb_matched(hv_sim, pd.DataFrame(), use_a3_a4=False)
    # 3. Wider pre-score>=88 clean pool (all sim_ok & non-vetoed before score>=88 gate)
    sel_wide = s1sh.make_shigh_records(hv_sim, thr=-999.0, use_a3_a4=True)
    return {
        "s_high_active": _fmt(sel_cb),
        "s_high_nocb": _fmt(sel_a34),
        "s_high_pre_a34_cb": _fmt(sel_pre_a34_cb),
        "s_high_wide": _fmt(sel_wide),
    }


def build_abn12_pools(cal: list[str], zdjk_fn: Any) -> dict[str, pd.DataFrame]:
    """Build exact Wave 4B/5B reset-fixed s_abn12 (S3_Pure & S4_Pure) pools."""
    fixed = fpa.build_abn12_with_reset_fix(cal)
    df_abn = pd.read_parquet(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/p1_abn12_trades_full.parquet")
    meta_lu = {}
    for r in df_abn.itertuples(index=False):
        meta_lu[(str(r.buy_d)[:10], str(r.code6).zfill(6))] = {
            "ds_zt": int(r.t1_days_since_last_zt),
            "space_10d100_t1": float(r.t1_space_10d100),
            "space_30d200_t1": float(r.t1_space_30d200),
            "min_abn_space_t1": float(r.t1_min_abn_space),
            "real_turn_t1": float(r.t1_real_turn_pct),
            "reg_risk_10d": int(r.t1_reg_risk_10d),
            "max_streak_20d": int(r.t1_max_streak_20d),
        }

    out: dict[str, pd.DataFrame] = {}
    for lbl, key in [("s_abn12_s3", "s3_fixed"), ("s_abn12_s4", "s4_fixed")]:
        d30, d80 = fixed[key]
        m = d80.copy()
        m["net_ret_080"] = d80["net_ret"].astype(float)
        m["net_ret_030"] = d30["net_ret"].astype(float)
        m["mtm_080"] = [json.loads(x) for x in d80["mtm_pairs_json"]]
        m["mtm_030"] = [json.loads(x) for x in d30["mtm_pairs_json"]]
        m["sig_date"] = m["sig_date"].astype(str).str[:10]
        m["buy_date"] = m["buy_date"].astype(str).str[:10]
        m["exit_date"] = m["exit_date"].astype(str).str[:10]
        m["code6"] = m["code6"].astype(str).str.zfill(6)
        m["zdjk_strict"] = [bool(zdjk_fn(r.sig_date, r.buy_date, r.code6)) for r in m.itertuples(index=False)]
        m = m[~m["zdjk_strict"]].copy()
        for kcol in ("ds_zt", "space_10d100_t1", "space_30d200_t1", "min_abn_space_t1", "real_turn_t1", "reg_risk_10d", "max_streak_20d"):
            m[kcol] = [meta_lu.get((r.buy_date, r.code6), {}).get(kcol, np.nan) for r in m.itertuples(index=False)]
        out[lbl] = m.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    return out


def build_all_baselines(force: bool = False) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_BASES.exists() and not force:
        return pickle.load(open(CACHE_BASES, "rb"))

    t0 = time.time()
    cal, hs_map = load_cal_and_hs300()
    zd_df = fpa.load_zdjk_records()
    zdjk_fn = fpa.make_strict_zdjk_checker(zd_df)

    df5 = extract_5ban_full_2021_20261209(zdjk_fn)
    m_a34 = (df5["space_10d100_t1"].fillna(100.0) > 0.0) & (df5["space_30d200_t1"].fillna(200.0) > 15.0)
    m_clean = (df5["reg_any_flag"] == 0) & (~df5["zdjk_strict"]) & (df5["reg_letter_10d"].fillna(0) == 0) & m_a34
    s5_active_sw = df5[(df5["mkt"] == "SZ") & m_clean & (df5["mkt_t"] < 2.2) & np.where(df5["buy_date"] >= "2026-01-01", df5["sw_26"], df5["sw_5y"])].copy()
    s5_sz_nosw = df5[(df5["mkt"] == "SZ") & m_clean & (df5["mkt_t"] < 2.2)].copy()
    s5_wide_clean = df5[m_clean].copy()
    s5_wide_raw = df5.copy()

    sh_pools = build_shigh_pools(zdjk_fn)
    abn_pools = build_abn12_pools(cal, zdjk_fn)

    bundle = {
        "cal": cal,
        "hs_map": hs_map,
        "pools": {
            "s_5ban_active_sw": s5_active_sw.reset_index(drop=True),
            "s_5ban_sz_nosw": s5_sz_nosw.reset_index(drop=True),
            "s_5ban_wide_clean": s5_wide_clean.reset_index(drop=True),
            "s_5ban_wide_raw": s5_wide_raw.reset_index(drop=True),
            **sh_pools,
            **abn_pools,
        },
    }
    pickle.dump(bundle, open(CACHE_BASES, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[step1] Built all baselines in {time.time() - t0:.1f}s:")
    for nm, pdf in bundle["pools"].items():
        print(f"  - {nm:20s}: n={len(pdf):4d} ({pdf['buy_date'].min()}..{pdf['buy_date'].max()})")
    return bundle


if __name__ == "__main__":
    build_all_baselines(force=True)
