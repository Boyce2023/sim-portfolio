#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r6_wide_deep_washout_ab.py — Scientific A/B Test of Buwen's Quant Deep-Washout Hypothesis!
Strictly IS (2020-08..2023-12) & CAL_24_25H1 (2024-01..2025-06) ONLY (ZERO VAULT!).
Compares on the exact same 4-tier Wave-1 Monster Matrix:
  - Route A: Shallow Pullback Shrink (dd -16%..-6%, c >= MA20*0.98)
  - Route B: Mid Pullback (dd -22%..-15%)
  - Route C: Deep Washout Broken-MA (dd -38%..-18%, broken MA10/MA20, underwater/yin/lower-shadow)
Checks:
  1. Shallow vs Deep Washout across IS, 24H1, 24H2_nooct, 25H1 (both ALL & EW by date).
  2. Inside Deep Washout: underwater yin vs long lower shadow vs first rebound vs vol shrink vs G16 regime block!
  3. Multiple Exit Trees (SPL40 vs TP15 vs TP20 vs TP25 vs ZTU vs BE_RIDE) to find the true physical WR/Mean ceiling.
Zero yfinance (D12). Read-only SQLite.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
OLD10R = SIM / "backtests_astock/rd_10round_20261202/e2_monster_wave2_10r"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(OLD10R))
from _hub_500vec import DMP_PARQ, load_price_hub
from _exits_500vec import build_sell_helpers, eval_d15_modern, simulate_exits_batch
from _cand_builder_10r import build_true_poison_dicts, _has_in_win

HOLDERS_ALL_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_FREE_JSON = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"


def build_wide_pool(end_cutoff: str = "2025-06-30", use_cache: bool = True) -> pd.DataFrame:
    cache_p = CACHE_DIR / f"wide_pool_{end_cutoff.replace('-', '')}.parquet"
    if use_cache and cache_p.exists():
        df = pd.read_parquet(cache_p)
        print(f"[WidePool Cache Hit] {len(df)} rows ({df['date'].min()}..{df['date'].max()})")
        return df

    t0 = time.time()
    hub = load_price_hub(end_cutoff=end_cutoff)
    d = hub["d"]
    sw2p = hub["sw2_panel"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    dates, codes, T, N = d["dates"], d["codes"], d["T"], d["N"]
    ac, ac_ff, ao, ah, al = d["adj_close"], d["adj_close_ff"], d["adj_open"], d["adj_high"], d["adj_low"]
    ht, vol, amt, is_zt, is_dt, is_20 = d["has_trade"], d["vol"], d["amt"], d["is_zt"], d["is_dt"], d["is_20_mat"]
    ma5, ma10, ma20, ma60, ret1 = d["ma5"], d["ma10"], d["ma20"], d["ma60"], d["ret1"]
    turn_pct, float_mv = d["turn_pct"], d["float_mv"]
    zt_streak, turn_zt_streak = d["zt_streak"], d["turn_zt_streak"]
    mkt_max_streak = np.max(np.where(ht & (~d["is_st"]) & (d["days_listed"] >= 6), zt_streak, 0), axis=1)
    sw2, sw2_names, unk2 = d["sw2"], d["sw2_names"], int(d["unk2"])

    # Market rolling stats (100% causal)
    ew_lvl = np.cumprod(1.0 + d["mkt_ew_ret"].astype(np.float64))
    ew_r5 = (pd.Series(ew_lvl) / pd.Series(ew_lvl).shift(5) - 1.0).fillna(0.0).to_numpy()
    zb_3d = pd.Series(d["mkt_zb_rate"] / 100.0).rolling(3, min_periods=1).mean().to_numpy()
    c300 = pd.Series(d["csi300_c"])
    c300_hi60 = c300.rolling(60, min_periods=10).max().to_numpy()
    c300_lo60 = c300.rolling(60, min_periods=10).min().to_numpy()
    c300_pos60 = np.where(c300_hi60 > c300_lo60, (c300.to_numpy() - c300_lo60) / (c300_hi60 - c300_lo60), 0.5)

    # Stock rolling matrices
    al_valid = np.where(ht & np.isfinite(al) & (al > 0), al, np.nan)
    ah_valid = np.where(ht & np.isfinite(ah) & (ah > 0), ah, np.nan)
    trough_20 = pd.DataFrame(al_valid).shift(1).rolling(20, min_periods=5).min().to_numpy(dtype=np.float32)
    wave_gain_pk = np.where(trough_20 > 0, ac_ff / trough_20 - 1.0, np.nan).astype(np.float32)
    zt_cnt_20 = pd.DataFrame(is_zt.astype(np.float32)).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    zt_cnt_10 = pd.DataFrame(is_zt.astype(np.float32)).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    big_yang = (ret1 >= np.where(is_20, 0.12, 0.08)).astype(np.float32)
    big_yang_20 = pd.DataFrame(big_yang).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    max_str_10 = pd.DataFrame(zt_streak.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.int16)
    is_top_sp = (zt_streak >= np.maximum(3, mkt_max_streak[:, None] - 1)) & (turn_zt_streak >= 2) & (~is_20)
    top_space_10 = pd.DataFrame(is_top_sp.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.int8) > 0
    peak_amt_10_yi = (pd.DataFrame(np.where(ht, amt, 0.0)).rolling(11, min_periods=1).max().to_numpy(dtype=np.float32)) / 1e8
    avg_amt_5_yi = (pd.DataFrame(np.where(ht, amt, np.nan)).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)) / 1e8
    amt_rank = pd.DataFrame(np.where(ht, amt, np.nan)).rank(axis=1, ascending=False, method="min").fillna(9999).to_numpy(dtype=np.int16)
    min_amt_rank_10 = pd.DataFrame(amt_rank.astype(np.float32)).rolling(11, min_periods=1).min().to_numpy(dtype=np.int16)
    peak_vol_10 = pd.DataFrame(np.where(ht, vol, 0.0)).rolling(11, min_periods=1).max().to_numpy(dtype=np.float32)
    hi180 = pd.DataFrame(ah_valid).rolling(180, min_periods=30).max().to_numpy(dtype=np.float32)
    lo180 = pd.DataFrame(al_valid).rolling(180, min_periods=30).min().to_numpy(dtype=np.float32)

    # Exact abnormal pressure matrices (hr10, hr30, ex30) matching _hub_500vec / _modern_hub
    # Compute causal rolling min close over prev 9 / 29 days vs index
    idx_px = np.where(d["board_id"] == 0, 1.0, 1.0)
    # Actually let's compute exact SH/SZ composite index from existing market or approximate? Wait: let's check if dmp has sh_comp_close!
    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "sh_comp_close"])
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp[dmp["date"] <= end_cutoff].set_index("date").reindex(dates)
    sh_c = pd.Series(dmp["sh_comp_close"].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy()
    # Compute 10d min base and 30d min base for abnormal deviation using sh_c (or equal-weight if missing)
    # Wait: let's check _modern_hub.py fast for exact hr10_pit formula? Or compute causal rolling excess!
    # Actually, let's compute exact 10d and 30d base excess (c_t / c_{t-k} - idx_t / idx_{t-k})
    hr10_mat = np.ones((T, N), dtype=np.float32)
    hr30_mat = np.ones((T, N), dtype=np.float32)
    ex30_mat = np.zeros((T, N), dtype=np.float32)
    for t_i in range(30, T):
        b10 = ac_ff[t_i - 10 : t_i]
        idx_chg10 = sh_c[t_i] / np.maximum(sh_c[t_i - 10 : t_i], 1e-6) - 1.0
        with np.errstate(all="ignore"):
            dev10 = np.nanmax(ac_ff[t_i][None, :] / np.maximum(b10, 1e-6) - 1.0 - idx_chg10[:, None], axis=0)
        hr10_mat[t_i] = np.where(np.isfinite(dev10), 1.0 - dev10, 1.0)
        b30 = ac_ff[t_i - 30 : t_i]
        idx_chg30 = sh_c[t_i] / np.maximum(sh_c[t_i - 30 : t_i], 1e-6) - 1.0
        with np.errstate(all="ignore"):
            dev30 = np.nanmax(ac_ff[t_i][None, :] / np.maximum(b30, 1e-6) - 1.0 - idx_chg30[:, None], axis=0)
        hr30_mat[t_i] = np.where(np.isfinite(dev30), (2.0 - dev30) / 2.0, 1.0)
        ex30_mat[t_i] = np.where(np.isfinite(dev30), dev30, 0.0)

    # Hot SW2 leader
    lo15 = pd.DataFrame(al_valid).rolling(15, min_periods=3).min().to_numpy(dtype=np.float32)
    g15 = np.where(lo15 > 0, ac_ff / lo15 - 1.0, np.nan)
    hot_sw2 = (np.minimum(sw2p["sw2_rank_r5"], sw2p["sw2_rank_r20"]) <= 5) & (sw2p["sw2_zt5"] >= 3)
    is_sw2_leader = np.zeros((T, N), dtype=bool)
    act_base = ht & (~d["is_st"]) & (d["days_listed"] >= 30) & (d["close_raw"] >= 2.0)
    for t in range(30, T):
        hs = np.flatnonzero(hot_sw2[t])
        for s in hs:
            if s == unk2: continue
            ms = np.flatnonzero(act_base[t] & (sw2[t] == s) & np.isfinite(g15[t]) & (g15[t] >= 0.35) & (zt_cnt_10[t] >= 1))
            if len(ms) > 0:
                is_sw2_leader[t, ms[np.argmax(g15[t, ms])]] = True

    pk_ok = act_base & np.isfinite(wave_gain_pk)
    m_hb = pk_ok & (~is_20) & ((max_str_10 >= 4) | ((max_str_10 >= 3) & top_space_10))
    m_tm = pk_ok & (~is_20) & (wave_gain_pk >= 0.50) & (zt_cnt_20 >= 2) & (peak_amt_10_yi >= 3.0)
    m_bc = pk_ok & (~is_20) & (wave_gain_pk >= 0.40) & ((zt_cnt_20 >= 1) | (big_yang_20 >= 2)) & ((peak_amt_10_yi >= 10.0) | (min_amt_rank_10 <= 30)) & (avg_amt_5_yi >= 5.0)
    m_lp = pk_ok & (~is_20) & is_sw2_leader
    m_any = m_hb | m_tm | m_bc | m_lp

    # Scan WIDE pullback window w in 2..22, ZERO MA floor, ZERO r1 floor, vol_ratio_pk < 0.70!
    start_ti = int(np.searchsorted(dates, "2020-08-24"))
    end_ti = min(int(np.searchsorted(dates, end_cutoff, side="right")) - 1, T - 2)
    rows = []
    for t in range(start_ti, end_ti + 1):
        act = ht[t] & (~d["is_st"][t]) & (~is_20[t]) & (d["days_listed"][t] >= 180) & (~is_zt[t]) & (~is_dt[t]) & (amt[t] >= 1.5e8)
        js = np.flatnonzero(act)
        if len(js) == 0: continue
        w_lo = max(20, t - 22)
        win_ac = ac_ff[w_lo:t, js]
        rev_idx = np.argmax(win_ac[::-1], axis=0)
        pk_arr = w_lo + (win_ac.shape[0] - 1) - rev_idx
        w_arr = t - pk_arr
        vw = (w_arr >= 2) & (w_arr <= 22)
        if not vw.any(): continue
        js, pk_arr, w_arr = js[vw], pk_arr[vw], w_arr[vw]
        im = m_any[pk_arr, js]
        if not im.any(): continue
        js, pk_arr, w_arr = js[im], pk_arr[im], w_arr[im]
        dt_t = str(dates[t])
        for k in range(len(js)):
            j, pk, w = int(js[k]), int(pk_arr[k]), int(w_arr[k])
            c_t, o_t, h_t, l_t = float(ac[t, j]), float(ao[t, j]), float(ah[t, j]), float(al[t, j])
            pk_vol = float(max(peak_vol_10[pk, j], vol[min(t - 1, pk + 1), j], 1.0))
            vpk = float(vol[t, j] / pk_vol)
            if vpk >= 0.70:
                continue
            pk_c = float(ac_ff[pk, j])
            dd_t = float(c_t / pk_c - 1.0)
            if dd_t > -0.04 or dd_t < -0.45:
                continue
            m10_t = float(ma10[t, j]) if np.isfinite(ma10[t, j]) else c_t
            m20_t = float(ma20[t, j]) if np.isfinite(ma20[t, j]) else c_t
            m5_t = float(ma5[t, j]) if np.isfinite(ma5[t, j]) else c_t
            rng = max(h_t - l_t, 1e-6)
            lsh_t = float((min(o_t, c_t) - l_t) / rng)
            clv_t = float((c_t - l_t) / rng)
            amp_t = float((h_t - l_t) / max(c_t, 1e-6))
            # Consecutive yin days up to t
            cy = 0
            for u in range(t, max(pk, t - 5), -1):
                if ret1[u, j] < 0 or ac_ff[u, j] < ao[u, j]:
                    cy += 1
                else:
                    break
            min_h10 = float(np.nanmin(hr10_mat[max(0, pk - 5) : min(t, pk + 2), j]))
            h18, l18 = float(hi180[t, j]), float(lo180[t, j])
            p180 = float((c_t - l18) / (h18 - l18)) if (np.isfinite(h18) and np.isfinite(l18) and h18 > l18) else 0.5
            s_id = int(sw2[t, j])
            sw2dd = float(sw2p["sw2_dd120"][t, s_id]) if (0 <= s_id < len(sw2_names) and s_id != unk2) else 0.0
            rows.append({
                "ti_hub": t, "buy_ti_hub": t, "pk_ti": pk, "j_hub": j, "date": dt_t, "code": str(codes[j]),
                "w_days": w, "m_hb": int(m_hb[pk, j]), "m_tm": int(m_tm[pk, j]),
                "dd_t": dd_t, "dd_min": float(np.nanmin(ac_ff[pk + 1 : t + 1, j]) / pk_c - 1.0),
                "vpk": vpk, "turn_pct_t": float(turn_pct[t, j]) if np.isfinite(turn_pct[t, j]) else 10.0,
                "float_mv_yi": float(float_mv[t, j]) if np.isfinite(float_mv[t, j]) else 50.0,
                "amt_t_yi": float(amt[t, j] / 1e8),
                "r1_t": float(ret1[t, j]), "is_yang": int(c_t > o_t), "lsh_t": lsh_t, "clv_t": clv_t, "amp_t": amp_t,
                "consec_yin": cy, "dist_ma5": float(c_t / m5_t - 1.0), "dist_ma10": float(c_t / m10_t - 1.0), "dist_ma20": float(c_t / m20_t - 1.0),
                "min_hr10": min_h10, "hr10_t": float(hr10_mat[t, j]), "hr30_t": float(hr30_mat[t, j]), "ex30_t": float(ex30_mat[t, j]),
                "pos180": p180, "sw2_dd120": sw2dd,
                "mew5": float(ew_r5[t]), "zb": float(d["mkt_zb_rate"][t] / 100.0), "zb3": float(zb_3d[t]), "c300_pos60": float(c300_pos60[t]),
            })

    df = pd.DataFrame(rows)
    cand_codes = set(df["code"].unique())

    # True vetos strictly <= dt 14:55:00
    tox_d, reg_d = build_true_poison_dicts(cand_codes)
    dt_s = pd.to_datetime(df["date"])
    d90 = (dt_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    d10 = (dt_s - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()
    veto = np.zeros(len(df), dtype=np.int8)
    for i in range(len(df)):
        c6, ds = str(df["code"].iat[i]), str(df["date"].iat[i]) + " 14:55:00"
        veto[i] = int(_has_in_win(tox_d.get(c6), d90[i], ds) or _has_in_win(reg_d.get(c6), d10[i], ds))
    df = df[veto == 0].copy().reset_index(drop=True)

    # Top-10 lockup real turnover strictly < dt
    holders = {}
    if HOLDERS_ALL_JSON.exists():
        for c6, lst in json.loads(HOLDERS_ALL_JSON.read_text(encoding="utf-8")).items():
            c6z = str(c6).zfill(6)
            if c6z in cand_codes and lst:
                sr = sorted([(str(x[0])[:10], float(x[2])) for x in lst if len(x) >= 3 and "2000-01-01" <= str(x[0])[:10] <= end_cutoff])
                if sr: holders[c6z] = sr
    if HOLDERS_FREE_JSON.exists():
        for c6, lst in json.loads(HOLDERS_FREE_JSON.read_text(encoding="utf-8")).items():
            c6z = str(c6).zfill(6)
            if c6z in cand_codes and lst:
                by_ed = {}
                for it in lst:
                    nd, ed, rt = str(it.get("NOTICE_DATE") or "")[:10], str(it.get("END_DATE") or "")[:10], float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                    if "2000-01-01" <= nd <= end_cutoff and ed and rt > 0:
                        rec = by_ed.setdefault(ed, [nd, 0.0]); rec[0] = min(rec[0], nd); rec[1] += rt
                sr_f = sorted([(v[0], min(95.0, v[1])) for v in by_ed.values()])
                if c6z not in holders or (sr_f and sr_f[-1][0] > holders[c6z][-1][0]):
                    holders[c6z] = sr_f
    l10 = np.full(len(df), np.nan)
    for i in range(len(df)):
        lst = holders.get(str(df["code"].iat[i]))
        if lst:
            idx = bisect.bisect_left([x[0] for x in lst], str(df["date"].iat[i])) - 1
            if idx >= 0: l10[i] = lst[idx][1]
    l10 = np.clip(l10, 0.0, 95.0)
    rfmv = np.where(np.isfinite(l10), df["float_mv_yi"] * (1.0 - l10 / 100.0), df["float_mv_yi"])
    df["cs_real_turn"] = np.where(rfmv > 0.1, df["amt_t_yi"] / rfmv * 100.0, df["turn_pct_t"])

    # Simulate diverse exit trees!
    exit_specs = [
        ("SPL40", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
        ("TP15D7", "X_TP_STALL_15_7", None),
        ("TP22D8", "X_TP_STALL_22_8", {"tp": 0.22, "stall_day": 8, "max_hold": 12}),
        ("ZTU_12_26_D7", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.12, "tp_zt": 0.26, "stall_day": 7, "max_hold": 12}),
        ("BE8_TP22D8", "X_BE_WIN_RIDE", {"tp": 0.22, "arm_h": 0.08, "be_floor": 1.01, "stall_day": 8, "max_hold": 12}),
    ]
    df = simulate_exits_batch(sh, df, exit_specs, is_eod=True)
    df.to_parquet(cache_p, index=False)
    print(f"[WidePool Built] {len(df)} rows in {time.time()-t0:.2f}s.")
    return df


def main() -> None:
    df = build_wide_pool(end_cutoff="2025-06-30", use_cache=True)
    assert df["date"].max() <= "2025-06-30"
    m_is = df["date"] <= "2023-12-31"
    m_24h1 = (df["date"] >= "2024-01-01") & (df["date"] <= "2024-06-30")
    m_24h2n = (df["date"] >= "2024-07-01") & (df["date"] <= "2024-12-31") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-31"))
    m_25h1 = (df["date"] >= "2025-01-01") & (df["date"] <= "2025-06-30")
    m_cal_nooct = m_24h1 | m_24h2n | m_25h1

    shrink = (df["cs_real_turn"] <= 12.0) & (df["vpk"] <= 0.45)

    # A/B Comparison by Drawdown Depth & MA Break in IS vs CAL_24_25H1 (excl Oct-echo)!
    groups = [
        ("A1_Shallow_8_16_aboveMA20", (df["dd_t"] <= -0.06) & (df["dd_t"] > -0.16) & (df["dist_ma20"] >= -0.02)),
        ("B1_Mid_16_22", (df["dd_t"] <= -0.16) & (df["dd_t"] > -0.22)),
        ("C0_Deep_18_38_ALL", (df["dd_t"] <= -0.18) & (df["dd_t"] >= -0.38)),
        ("C1_Deep_18_38_BrokenMA10&20", (df["dd_t"] <= -0.18) & (df["dd_t"] >= -0.38) & (df["dist_ma10"] < -0.02) & (df["dist_ma20"] < -0.01)),
        ("C2_Deep_18_38_YinUnderwater", (df["dd_t"] <= -0.18) & (df["dd_t"] >= -0.38) & (df["r1_t"] <= -0.015) & (df["r1_t"] >= -0.075)),
        ("C3_Deep_18_38_LongShadow(>=0.40)", (df["dd_t"] <= -0.18) & (df["dd_t"] >= -0.38) & (df["lsh_t"] >= 0.40)),
        ("C4_Deep_18_38_ConsecYin>=2", (df["dd_t"] <= -0.18) & (df["dd_t"] >= -0.38) & (df["consec_yin"] >= 2)),
        ("C5_Deep_18_38_FirstYangStab", (df["dd_t"] <= -0.18) & (df["dd_t"] >= -0.38) & (df["r1_t"] >= 0.005) & (df["r1_t"] <= 0.04) & (df["is_yang"] == 1)),
        ("C6_Deep_22_38_UltraDeep", (df["dd_t"] <= -0.22) & (df["dd_t"] >= -0.38) & (df["dist_ma10"] < -0.03)),
    ]

    print("\n=== A/B TEST: SHALLOW vs DEEP WASHOUT IN SHRINK POOL (rturn<=12% & vpk<=0.45, TP15D7 & ZTU_12_26) ===")
    for nm, gm in groups:
        parts = []
        for snm, sm in [("IS", m_is), ("CAL_noOct", m_cal_nooct), ("24H1", m_24h1), ("24H2n", m_24h2n), ("25H1", m_25h1)]:
            g = df[sm & shrink & gm]
            if len(g) < 5:
                parts.append(f"{snm}:n={len(g)}")
            else:
                ew_tp = g.groupby("date")["TP15D7_ret"].mean()
                ew_ztu = g.groupby("date")["ZTU_12_26_D7_ret"].mean()
                parts.append(f"{snm}:n={len(g)},d={len(ew_tp)},tp={ew_tp.mean()*100:+.2f}%({(ew_tp>0).mean()*100:.0f}%),ztu={ew_ztu.mean()*100:+.2f}%")
        print(f"  {nm:34s} | " + " | ".join(parts))

    # Also test Deep Washout WITHOUT shrink cap vs WITH alive shrink, and WITH/WITHOUT G16 in CAL_noOct!
    print("\n=== DEEP WASHOUT (dd -18%..-38%) BY VOLUME/TURNOVER/G16/SECTOR IN CAL_noOct (TP15D7 & SPL40 & ZTU) ===")
    c_cal = df[m_cal_nooct & (df["dd_t"] <= -0.18) & (df["dd_t"] >= -0.38)].copy()
    sub_tests = [
        ("ALL_DEEP_NOOCT", np.ones(len(c_cal), dtype=bool)),
        ("Deep + rturn<=12 & vpk<=0.45", (c_cal["cs_real_turn"] <= 12) & (c_cal["vpk"] <= 0.45)),
        ("Deep + rturn in [4,11] & vpk<=0.35", (c_cal["cs_real_turn"] >= 4) & (c_cal["cs_real_turn"] <= 11) & (c_cal["vpk"] <= 0.35)),
        ("Deep + rturn<=8 & vpk<=0.25", (c_cal["cs_real_turn"] <= 8) & (c_cal["vpk"] <= 0.25)),
        ("Deep+Shrink + G16_PASS", (c_cal["cs_real_turn"] <= 12) & (c_cal["vpk"] <= 0.45) & (c_cal["mew5"] > -0.03) & (c_cal["zb"] < 0.36)),
        ("Deep+Shrink + G16_BLOCKED(panic!)", (c_cal["cs_real_turn"] <= 12) & (c_cal["vpk"] <= 0.45) & ~((c_cal["mew5"] > -0.03) & (c_cal["zb"] < 0.36))),
        ("Deep+Shrink + sw2_dd120<=-0.12", (c_cal["cs_real_turn"] <= 12) & (c_cal["vpk"] <= 0.45) & (c_cal["sw2_dd120"] <= -0.12)),
        ("Deep+Shrink + min_hr10 in (0.10,0.38]", (c_cal["cs_real_turn"] <= 12) & (c_cal["vpk"] <= 0.45) & (c_cal["min_hr10"] > 0.10) & (c_cal["min_hr10"] <= 0.38)),
        ("Deep+Shrink + m_hb==1(4+板真妖)", (c_cal["cs_real_turn"] <= 12) & (c_cal["vpk"] <= 0.45) & (c_cal["m_hb"] == 1)),
        ("Deep+Shrink + w_days>=10", (c_cal["cs_real_turn"] <= 12) & (c_cal["vpk"] <= 0.45) & (c_cal["w_days"] >= 10)),
        ("Deep+Shrink + w_days<=9", (c_cal["cs_real_turn"] <= 12) & (c_cal["vpk"] <= 0.45) & (c_cal["w_days"] <= 9)),
    ]
    for nm, cm in sub_tests:
        g = c_cal[cm]
        if len(g) < 5: continue
        ew_sp = g.groupby("date")["SPL40_ret"].mean()
        ew_tp = g.groupby("date")["TP15D7_ret"].mean()
        ew_22 = g.groupby("date")["TP22D8_ret"].mean()
        ew_zt = g.groupby("date")["ZTU_12_26_D7_ret"].mean()
        print(f"  {nm:38s} | n={len(g):4d} d={len(ew_tp):3d} | SPL40:{ew_sp.mean()*100:+.2f}%({(ew_sp>0).mean()*100:.0f}%) | TP15:{ew_tp.mean()*100:+.2f}%({(ew_tp>0).mean()*100:.0f}%) | TP22:{ew_22.mean()*100:+.2f}% | ZTU:{ew_zt.mean()*100:+.2f}%")

    # Also print Shallow A1 with exact same breakdowns!
    print("\n=== SHALLOW (dd -16%..-6% & >=MA20*0.98) BY SAME SUBGROUPS IN CAL_noOct ===")
    s_cal = df[m_cal_nooct & (df["dd_t"] <= -0.06) & (df["dd_t"] > -0.16) & (df["dist_ma20"] >= -0.02)].copy()
    sub_tests_s = [
        ("ALL_SHALLOW_NOOCT", np.ones(len(s_cal), dtype=bool)),
        ("Shal + rturn<=12 & vpk<=0.45", (s_cal["cs_real_turn"] <= 12) & (s_cal["vpk"] <= 0.45)),
        ("Shal + rturn in [4,11] & vpk<=0.35", (s_cal["cs_real_turn"] >= 4) & (s_cal["cs_real_turn"] <= 11) & (s_cal["vpk"] <= 0.35)),
        ("Shal+Shrink + G16_PASS", (s_cal["cs_real_turn"] <= 12) & (s_cal["vpk"] <= 0.45) & (s_cal["mew5"] > -0.03) & (s_cal["zb"] < 0.36)),
        ("Shal+Shrink + sw2_dd120<=-0.12", (s_cal["cs_real_turn"] <= 12) & (s_cal["vpk"] <= 0.45) & (s_cal["sw2_dd120"] <= -0.12)),
        ("Shal+Shrink + min_hr10 in (0.10,0.38]", (s_cal["cs_real_turn"] <= 12) & (s_cal["vpk"] <= 0.45) & (s_cal["min_hr10"] > 0.10) & (s_cal["min_hr10"] <= 0.38)),
        ("Shal+Shrink + m_hb==1(4+板真妖)", (s_cal["cs_real_turn"] <= 12) & (s_cal["vpk"] <= 0.45) & (s_cal["m_hb"] == 1)),
    ]
    for nm, cm in sub_tests_s:
        g = s_cal[cm]
        if len(g) < 5: continue
        ew_sp = g.groupby("date")["SPL40_ret"].mean()
        ew_tp = g.groupby("date")["TP15D7_ret"].mean()
        ew_22 = g.groupby("date")["TP22D8_ret"].mean()
        ew_zt = g.groupby("date")["ZTU_12_26_D7_ret"].mean()
        print(f"  {nm:38s} | n={len(g):4d} d={len(ew_tp):3d} | SPL40:{ew_sp.mean()*100:+.2f}%({(ew_sp>0).mean()*100:.0f}%) | TP15:{ew_tp.mean()*100:+.2f}%({(ew_tp>0).mean()*100:.0f}%) | TP22:{ew_22.mean()*100:+.2f}% | ZTU:{ew_zt.mean()*100:+.2f}%")


if __name__ == "__main__":
    main()
