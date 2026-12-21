#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 1: Mine all 221 L3 track waves (2021-2026) and profile New Elastic Leaders vs Old Leaders."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_data import OUT_DIR, board_type, load_daily_panel, load_l3_tracks, load_stock_names, mcap_tier

def build_stock_matrices(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = df.drop_duplicates(["date", "code6"], keep="last")
    adj = df.pivot(index="date", columns="code6", values="adj_close").sort_index()
    cls = df.pivot(index="date", columns="code6", values="close").sort_index()
    opn = df.pivot(index="date", columns="code6", values="open").sort_index()
    hi = df.pivot(index="date", columns="code6", values="high").sort_index()
    lo = df.pivot(index="date", columns="code6", values="low").sort_index()
    vol = df.pivot(index="date", columns="code6", values="volume").sort_index()
    amt = df.pivot(index="date", columns="code6", values="amount").sort_index()
    osh = df.pivot(index="date", columns="code6", values="oshare").sort_index()
    trn = df.pivot(index="date", columns="code6", values="turn").sort_index()

    ret1 = adj.pct_change(fill_method=None)
    mcap = (cls * osh) / 1e8
    lim_thr = pd.Series({c: (0.195 if board_type(c) == "20cm" else (0.295 if board_type(c) == "30cm_BJ" else 0.095)) for c in adj.columns})
    is_zt = ret1.ge(lim_thr, axis=1)
    is_yizi = is_zt & (opn == hi) & (hi == lo) & (lo == cls)

    ret_pre60 = adj.shift(1) / adj.shift(61) - 1.0
    ret_pre120 = adj.shift(1) / adj.shift(121) - 1.0
    ret_pre5 = adj.shift(1) / adj.shift(6) - 1.0
    hi250 = adj.shift(1).rolling(250, min_periods=60).max()
    dd250 = adj.shift(1) / hi250 - 1.0
    vol_ma20_pre = vol.shift(6).rolling(20, min_periods=10).mean()
    vol_ma5_pre = vol.shift(1).rolling(5, min_periods=3).mean()
    vol_ratio_pre5 = vol_ma5_pre / vol_ma20_pre.replace(0, np.nan)
    zt_cnt_60 = is_zt.shift(1).rolling(60, min_periods=1).sum()
    zt_cnt_5 = is_zt.shift(1).rolling(5, min_periods=1).sum()

    return {
        "adj": adj, "ret1": ret1, "mcap": mcap, "vol": vol, "amt": amt, "turn": trn,
        "is_zt": is_zt, "is_yizi": is_yizi, "ret_pre60": ret_pre60, "ret_pre120": ret_pre120,
        "ret_pre5": ret_pre5, "dd250": dd250, "vol_ratio_pre5": vol_ratio_pre5,
        "zt_cnt_60": zt_cnt_60, "zt_cnt_5": zt_cnt_5,
    }

def extract_waves_for_track(track: dict, mats: dict[str, pd.DataFrame], names: dict[str, str]) -> tuple[list[dict], list[dict]]:
    codes = [c for c in track["codes"] if c in mats["adj"].columns]
    if len(codes) < 4:
        return [], []
    adj = mats["adj"][codes]
    dates = adj.index
    n_days = len(dates)

    fwd20 = adj.shift(-20) / adj - 1.0
    fwd30 = adj.shift(-30) / adj - 1.0
    med20 = fwd20.median(axis=1)
    med30 = fwd30.median(axis=1)
    cnt20 = fwd20.notna().sum(axis=1)
    valid_start = (dates >= pd.Timestamp("2021-01-04")) & (dates <= pd.Timestamp("2026-11-20")) & (cnt20 >= 4)
    trig = valid_start & ((med20 >= 0.15) | (med30 >= 0.20))
    score_series = np.maximum(med20.fillna(-9), med30.fillna(-9))

    waves, leader_rows = [], []
    prev_wave_top2: set[str] = set()
    i = 0
    while i < n_days:
        if not trig.iloc[i]:
            i += 1
            continue
        # Within local cluster of up to 15 trading days, pick the best wave start (true launch trough)
        win_end = min(n_days, i + 15)
        sub_trig = trig.iloc[i:win_end]
        cand_idx = [j for j in range(i, win_end) if trig.iloc[j]]
        best_i = max(cand_idx, key=lambda j: score_series.iloc[j])
        h = 30 if (pd.notna(med30.iloc[best_i]) and med30.iloc[best_i] >= max(0.20, med20.iloc[best_i] + 0.03)) else 20
        end_i = min(n_days - 1, best_i + h)
        t0, t_end = dates[best_i], dates[end_i]
        period = "2024_2026" if t0.year >= 2024 else "2021_2023"

        s_ret = (adj.iloc[end_i] / adj.iloc[best_i] - 1.0).dropna()
        if len(s_ret) < 4:
            i = best_i + 25
            continue
        tr_med = float(s_ret.median())
        tr_ew = float(s_ret.mean())
        active_codes = list(s_ret.index)

        # PIT rankings at t0-1
        pre_i = max(0, best_i - 1)
        mcap_t0 = mats["mcap"].iloc[pre_i][active_codes]
        pre120_t0 = mats["ret_pre120"].iloc[best_i][active_codes]
        pre60_t0 = mats["ret_pre60"].iloc[best_i][active_codes]
        tr_pre60_med = float(pre60_t0.median()) if pre60_t0.notna().any() else np.nan
        mcap_rank = mcap_t0.rank(ascending=False, method="min")
        pre120_rank = pre120_t0.rank(ascending=False, method="min")
        exc_pp = (s_ret - tr_med) * 100.0
        exc_rank = exc_pp.rank(ascending=False, method="min")

        # Launch window [best_i, best_i+4] and peak within [best_i, min(n_days-1, best_i+40)]
        l_end = min(n_days, best_i + 5)
        p_end = min(n_days, best_i + 41)
        adj_win = adj.iloc[best_i:p_end][active_codes]
        ret_win = adj_win.div(adj.iloc[best_i][active_codes], axis=1) - 1.0
        launch_ret5 = (adj.iloc[min(n_days - 1, best_i + 4)][active_codes] / adj.iloc[best_i][active_codes] - 1.0)
        launch_rank = launch_ret5.rank(ascending=False, method="min")
        zt_launch = mats["is_zt"].iloc[best_i:l_end][active_codes].sum(axis=0)
        vol_launch_ratio = (
            mats["vol"].iloc[best_i:l_end][active_codes].mean(axis=0)
            / mats["vol"].iloc[max(0, best_i - 20):best_i][active_codes].mean(axis=0).replace(0, np.nan)
        )

        wave_id = f"{track['track_key']}|{t0.strftime('%Y-%m-%d')}"
        waves.append({
            "wave_id": wave_id, "period": period, "year": t0.year,
            "group": track["group"], "l1": track["l1"], "seg": track["seg"],
            "t0": t0.strftime("%Y-%m-%d"), "t_end": t_end.strftime("%Y-%m-%d"), "horizon": h,
            "n_stocks": len(active_codes), "track_med_pct": round(tr_med * 100, 2),
            "track_ew_pct": round(tr_ew * 100, 2),
        })

        cur_top2 = set(exc_rank[exc_rank <= 2].index)
        for c in active_codes:
            rk = int(exc_rank[c])
            role = "top1" if rk == 1 else ("top2" if rk == 2 else "peer")
            is_mcap_old = bool(pd.notna(mcap_rank[c]) and mcap_rank[c] <= 2)
            is_ret_old = bool((pd.notna(pre120_rank[c]) and pre120_rank[c] <= 2) or (c in prev_wave_top2))
            if role in ("top1", "top2"):
                leader_type = "老龙头续强" if (is_mcap_old or is_ret_old) else "新弹性龙头逆袭"
                old_sub = "双料老龙" if (is_mcap_old and is_ret_old) else ("大市值老龙" if is_mcap_old else ("前期涨幅老龙" if is_ret_old else "纯新弹性龙"))
            else:
                leader_type, old_sub = "赛道普通同行", "同行"

            # Peak & exhaustion
            s_path = ret_win[c].dropna()
            if len(s_path) > 1:
                pk_dt = s_path.idxmax()
                pk_idx = dates.get_loc(pk_dt)
                pk_off = int(pk_idx - best_i)
                max_ret40 = float(s_path.max() * 100)
                post_i = min(n_days - 1, pk_idx + 20)
                post_dd20 = float((adj.iloc[post_i][c] / adj.iloc[pk_idx][c] - 1.0) * 100) if pd.notna(adj.iloc[post_i][c]) else np.nan
            else:
                pk_off, max_ret40, post_dd20 = np.nan, np.nan, np.nan

            leader_rows.append({
                "wave_id": wave_id, "period": period, "year": t0.year,
                "group": track["group"], "l1": track["l1"], "seg": track["seg"],
                "t0": t0.strftime("%Y-%m-%d"), "t_end": t_end.strftime("%Y-%m-%d"), "horizon": h,
                "code6": c, "name": names.get(c, c), "board": board_type(c),
                "role": role, "exc_rank": rk, "n_stocks": len(active_codes),
                "leader_type": leader_type, "old_sub": old_sub,
                "is_mcap_old": is_mcap_old, "is_ret_old": is_ret_old,
                "stock_ret_pct": round(float(s_ret[c] * 100), 2),
                "track_med_pct": round(tr_med * 100, 2),
                "excess_med_pp": round(float(exc_pp[c]), 2),
                "max_ret40_pct": round(max_ret40, 2) if pd.notna(max_ret40) else np.nan,
                "peak_day_off": pk_off, "post_peak_20d_dd_pct": round(post_dd20, 2) if pd.notna(post_dd20) else np.nan,
                "mcap_yi": round(float(mcap_t0[c]), 1) if pd.notna(mcap_t0[c]) else np.nan,
                "mcap_tier": mcap_tier(mcap_t0[c]),
                "mcap_rank": int(mcap_rank[c]) if pd.notna(mcap_rank[c]) else -1,
                "mcap_pct": round(float(mcap_rank[c] / len(active_codes)), 3) if pd.notna(mcap_rank[c]) else np.nan,
                "pre60_ret_pct": round(float(pre60_t0[c] * 100), 2) if pd.notna(pre60_t0[c]) else np.nan,
                "pre60_rel_pp": round(float((pre60_t0[c] - tr_pre60_med) * 100), 2) if pd.notna(pre60_t0[c]) and pd.notna(tr_pre60_med) else np.nan,
                "pre120_ret_pct": round(float(pre120_t0[c] * 100), 2) if pd.notna(pre120_t0[c]) else np.nan,
                "dd250_pct": round(float(mats["dd250"].iloc[best_i][c] * 100), 2) if pd.notna(mats["dd250"].iloc[best_i][c]) else np.nan,
                "pre5_ret_pct": round(float(mats["ret_pre5"].iloc[best_i][c] * 100), 2) if pd.notna(mats["ret_pre5"].iloc[best_i][c]) else np.nan,
                "zt_cnt_pre60": int(mats["zt_cnt_60"].iloc[best_i][c]) if pd.notna(mats["zt_cnt_60"].iloc[best_i][c]) else 0,
                "zt_cnt_pre5": int(mats["zt_cnt_5"].iloc[best_i][c]) if pd.notna(mats["zt_cnt_5"].iloc[best_i][c]) else 0,
                "zt_in_launch5": int(zt_launch[c]) if pd.notna(zt_launch[c]) else 0,
                "vol_ratio_pre5": round(float(mats["vol_ratio_pre5"].iloc[best_i][c]), 2) if pd.notna(mats["vol_ratio_pre5"].iloc[best_i][c]) else np.nan,
                "vol_ratio_launch5": round(float(vol_launch_ratio[c]), 2) if pd.notna(vol_launch_ratio[c]) else np.nan,
                "launch5_rank": int(launch_rank[c]) if pd.notna(launch_rank[c]) else -1,
                "launch5_ret_pct": round(float(launch_ret5[c] * 100), 2) if pd.notna(launch_ret5[c]) else np.nan,
            })
        prev_wave_top2 = cur_top2
        i = best_i + 30
    return waves, leader_rows


def summarize_group(df_sub: pd.DataFrame) -> dict:
    if len(df_sub) == 0:
        return {"n": 0}
    return {
        "n": int(len(df_sub)),
        "med_stock_ret_pct": round(float(df_sub["stock_ret_pct"].median()), 2),
        "med_excess_pp": round(float(df_sub["excess_med_pp"].median()), 2),
        "mean_excess_pp": round(float(df_sub["excess_med_pp"].mean()), 2),
        "med_mcap_yi": round(float(df_sub["mcap_yi"].median()), 1),
        "pct_mcap_lt150": round(float((df_sub["mcap_yi"] < 150).mean() * 100), 1),
        "pct_mcap_lt50": round(float((df_sub["mcap_yi"] < 50).mean() * 100), 1),
        "pct_20cm": round(float((df_sub["board"] == "20cm").mean() * 100), 1),
        "med_pre60_ret_pct": round(float(df_sub["pre60_ret_pct"].median()), 2),
        "med_pre60_rel_pp": round(float(df_sub["pre60_rel_pp"].median()), 2),
        "pct_deep_dd250_ge30": round(float((df_sub["dd250_pct"] <= -30).mean() * 100), 1),
        "pct_sideways_pre60": round(float(((df_sub["pre60_ret_pct"] >= -15) & (df_sub["pre60_ret_pct"] <= 15)).mean() * 100), 1),
        "pct_zt_pre60_ge1": round(float((df_sub["zt_cnt_pre60"] >= 1).mean() * 100), 1),
        "pct_zt_pre5_ge1": round(float((df_sub["zt_cnt_pre5"] >= 1).mean() * 100), 1),
        "pct_zt_launch5_ge1": round(float((df_sub["zt_in_launch5"] >= 1).mean() * 100), 1),
        "pct_launch5_top2": round(float((df_sub["launch5_rank"] <= 2).mean() * 100), 1),
        "med_vol_ratio_launch5": round(float(df_sub["vol_ratio_launch5"].median()), 2),
        "med_peak_day_off": round(float(df_sub["peak_day_off"].median()), 1),
        "med_post_peak_20d_dd": round(float(df_sub["post_peak_20d_dd_pct"].median()), 2),
    }

def main():
    tracks, _ = load_l3_tracks()
    names = load_stock_names()
    all_codes = {c for t in tracks for c in t["codes"]}
    df = load_daily_panel(all_codes, start_date="2020-06-01")
    mats = build_stock_matrices(df)

    all_waves, all_rows = [], []
    for t in tracks:
        w, r = extract_waves_for_track(t, mats, names)
        all_waves.extend(w)
        all_rows.extend(r)

    wdf = pd.DataFrame(all_waves)
    rdf = pd.DataFrame(all_rows)
    top2 = rdf[rdf["role"].isin(["top1", "top2"])].copy()

    wdf.to_csv(OUT_DIR / "all_track_waves.csv", index=False)
    rdf.to_parquet(OUT_DIR / "all_wave_stock_records.parquet", index=False)
    top2.to_csv(OUT_DIR / "top2_elastic_leaders.csv", index=False)

    summary = {"total_tracks_scanned": len(tracks), "total_waves": len(wdf), "periods": {}}
    for p in ["2024_2026", "2021_2023"]:
        pw = wdf[wdf["period"] == p]
        pr = rdf[rdf["period"] == p]
        pt = top2[top2["period"] == p]
        new_l = pt[pt["leader_type"] == "新弹性龙头逆袭"]
        old_l = pt[pt["leader_type"] == "老龙头续强"]
        peers = pr[pr["role"] == "peer"]
        by_grp = {}
        for g, gdf in pt.groupby("group"):
            gn = gdf[gdf["leader_type"] == "新弹性龙头逆袭"]
            by_grp[g] = {
                "top2_n": int(len(gdf)),
                "new_n": int(len(gn)),
                "new_share_pct": round(len(gn) / max(1, len(gdf)) * 100, 1),
                "new_med_excess_pp": round(float(gn["excess_med_pp"].median()), 1) if len(gn) else None,
                "old_med_excess_pp": round(float(gdf[gdf["leader_type"] == "老龙头续强"]["excess_med_pp"].median()), 1) if len(gdf) > len(gn) else None,
            }
        summary["periods"][p] = {
            "waves_n": int(len(pw)),
            "tracks_with_waves": int(pw["seg"].nunique()),
            "top2_n": int(len(pt)),
            "new_leader_n": int(len(new_l)),
            "new_leader_share_pct": round(len(new_l) / max(1, len(pt)) * 100, 1),
            "old_sub_counts": pt["old_sub"].value_counts().to_dict(),
            "profile_new_leader": summarize_group(new_l),
            "profile_old_leader": summarize_group(old_l),
            "profile_track_peer": summarize_group(peers),
            "mcap_tier_dist_new": new_l["mcap_tier"].value_counts(normalize=True).mul(100).round(1).to_dict(),
            "by_group": by_grp,
        }

    with open(OUT_DIR / "step1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
