#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 5: Quantify Youzi tape ignition mechanics & Low-Crowding + Chip-Clearing + Event x Youzi resonance (2024-2026)."""
from __future__ import annotations
import json, re, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_data import NOTICES_DB, OUT_DIR, ROOT, board_type, load_daily_panel

BROKER_PATH = ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet"
RESEARCH_FLAGS_PATH = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/research_stock_event_flags_5y_pit.parquet"
CHIP_CLEAR_RE = re.compile(r"减持.*(?:结果|实施完毕|计划完成|时间届满|提前终止)|员工持股计划.*(?:出售完毕|实施完毕|终止)|回购.*(?:实施结果|完成|进展)")
TOX_PREANN_RE = re.compile(r"业绩预告.*(?:预减|首亏|续亏|增亏|略减)")

def main():
    r24 = pd.read_parquet(OUT_DIR / "wave_stock_events_2024_2026.parquet")
    r24["code6"] = r24["code6"].astype(str).str.zfill(6)
    r24["t0_dt"] = pd.to_datetime(r24["t0"])
    codes = set(r24["code6"].unique())

    # 1. Load daily panel for fine-grained T-20..T+5 tape ignition features
    df = load_daily_panel(codes, start_date="2023-06-01").drop_duplicates(["date", "code6"], keep="last")
    adj = df.pivot(index="date", columns="code6", values="adj_close").sort_index()
    vol = df.pivot(index="date", columns="code6", values="volume").sort_index()
    amt = df.pivot(index="date", columns="code6", values="amount").sort_index()
    trn = df.pivot(index="date", columns="code6", values="turn").sort_index()
    ret1 = adj.pct_change(fill_method=None)
    lim_thr = pd.Series({c: (0.195 if board_type(c) == "20cm" else (0.295 if board_type(c) == "30cm_BJ" else 0.095)) for c in adj.columns})
    is_zt = ret1.ge(lim_thr, axis=1)
    dates = adj.index
    dt_to_idx = {d: i for i, d in enumerate(dates)}

    # Pre-compute rolling matrices
    amt_ma20_pre = amt.shift(1).rolling(20, min_periods=10).mean() / 1e8  # 亿
    vol_ma20_pre = vol.shift(1).rolling(20, min_periods=10).mean()
    trn_ma20_pre = trn.shift(1).rolling(20, min_periods=10).mean()
    zt_120 = is_zt.shift(1).rolling(120, min_periods=1).sum()
    # Consecutive ZT memory in past 120d: any 2+ board streak in past 120d
    zt_2b = (is_zt & is_zt.shift(1).fillna(False)).shift(1).rolling(120, min_periods=1).sum()

    # 2. Load broker reports (180d zero coverage blindspot)
    br = pd.read_parquet(BROKER_PATH)
    c_col = "sec_code" if "sec_code" in br.columns else ("code6" if "code6" in br.columns else [c for c in br.columns if "code" in c.lower()][0])
    d_col = "publish_date" if "publish_date" in br.columns else ("pub_date" if "pub_date" in br.columns else [c for c in br.columns if "date" in c.lower()][0])
    br["c6"] = br[c_col].astype(str).str.slice(0, 6).str.zfill(6)
    br["dt_int"] = (pd.to_datetime(br[d_col], errors="coerce").astype("int64") // 86400_000_000_000)
    br = br[br["c6"].isin(codes) & br["dt_int"].notna()]
    br_map: dict[str, np.ndarray] = {}
    for c6, g in br.groupby("c6"):
        br_map[c6] = np.sort(g["dt_int"].values)

    # 3. Load chip-clearing notices (减持实施完毕 / 员工持股清空 / 回购进展完成)
    with sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True) as con:
        nrows = con.execute(
            "SELECT sec_code, trade_date_avail, title FROM notices "
            "WHERE trade_date_avail >= '2023-09-01' AND trade_date_avail <= '2026-12-21'"
        ).fetchall()
    chip_map: dict[str, list[int]] = {}
    for sc, ds, ttl in nrows:
        if not sc or not ds or not ttl:
            continue
        c6 = str(sc).zfill(6)
        if c6 in codes and CHIP_CLEAR_RE.search(ttl):
            try:
                chip_map.setdefault(c6, []).append(int(pd.Timestamp(ds[:10]).value // 86400_000_000_000))
            except Exception:
                pass
    chip_arr_map = {k: np.sort(np.array(v, dtype=np.int64)) for k, v in chip_map.items()}

    # 4. Compute row-level tape ignition + crowding + blindspot + chip-clearing features
    n = len(r24)
    amt20_arr = np.full(n, np.nan)
    max_vratio_l5 = np.full(n, np.nan)
    max_tratio_l5 = np.full(n, np.nan)
    first_zt_off = np.full(n, np.nan)
    zt120_arr = np.zeros(n)
    has_2b_120 = np.zeros(n, dtype=np.int8)
    br_180_cnt = np.zeros(n)
    chip_clear_90 = np.zeros(n, dtype=np.int8)
    day0_3_ret = np.full(n, np.nan)

    t0_days = (r24["t0_dt"].astype("int64") // 86400_000_000_000).values
    c6_vals = r24["code6"].values
    t0_vals = r24["t0_dt"].values

    for i in range(n):
        c6 = c6_vals[i]
        ts = pd.Timestamp(t0_vals[i])
        idx = dt_to_idx.get(ts)
        if idx is None or c6 not in adj.columns:
            continue
        amt20_arr[i] = amt_ma20_pre.iat[idx, adj.columns.get_loc(c6)]
        zt120_arr[i] = zt_120.iat[idx, adj.columns.get_loc(c6)] or 0
        has_2b_120[i] = 1 if (zt_2b.iat[idx, adj.columns.get_loc(c6)] or 0) >= 1 else 0
        col_j = adj.columns.get_loc(c6)
        v_base = vol_ma20_pre.iat[idx, col_j]
        t_base = trn_ma20_pre.iat[idx, col_j]
        i_end5 = min(len(dates), idx + 6)
        if pd.notna(v_base) and v_base > 0:
            max_vratio_l5[i] = float(np.nanmax(vol.iloc[idx:i_end5, col_j].values) / v_base)
        if pd.notna(t_base) and t_base > 0:
            max_tratio_l5[i] = float(np.nanmax(trn.iloc[idx:i_end5, col_j].values) / t_base)
        # First ZT offset within [0, 15]
        zt_slice = is_zt.iloc[idx:min(len(dates), idx + 16), col_j].values
        zt_pos = np.where(zt_slice)[0]
        if len(zt_pos):
            first_zt_off[i] = int(zt_pos[0])
        if idx + 3 < len(dates) and pd.notna(adj.iat[idx, col_j]) and adj.iat[idx, col_j] > 0:
            day0_3_ret[i] = float((adj.iat[idx + 3, col_j] / adj.iat[idx, col_j] - 1.0) * 100.0)

        d0 = t0_days[i]
        b_arr = br_map.get(c6)
        if b_arr is not None:
            br_180_cnt[i] = int(np.searchsorted(b_arr, d0, side="right") - np.searchsorted(b_arr, d0 - 180, side="left"))
        ch_arr = chip_arr_map.get(c6)
        if ch_arr is not None:
            cnt = int(np.searchsorted(ch_arr, d0 + 5, side="right") - np.searchsorted(ch_arr, d0 - 90, side="left"))
            chip_clear_90[i] = 1 if cnt > 0 else 0

    r24["amt20_pre_yi"] = amt20_arr
    r24["max_vratio_l5"] = max_vratio_l5
    r24["max_tratio_l5"] = max_tratio_l5
    r24["first_zt_off"] = first_zt_off
    r24["zt_cnt_pre120"] = zt120_arr
    r24["has_2b_pre120"] = has_2b_120
    r24["broker_180d_cnt"] = br_180_cnt
    r24["is_broker_blindspot"] = (br_180_cnt == 0).astype(int)
    r24["chip_clear_90d"] = chip_clear_90
    r24["day0_3_ret_pct"] = day0_3_ret
    r24["day0_3_rank"] = r24.groupby("wave_id")["day0_3_ret_pct"].rank(ascending=False, method="min")
    # Track-relative low crowding: mcap < 150亿 AND amt20_pre < track median amt20
    tr_med_amt = r24.groupby("wave_id")["amt20_pre_yi"].transform("median")
    r24["is_low_crowding"] = ((r24["mcap_yi"] < 150) & (r24["amt20_pre_yi"] <= tr_med_amt)).astype(int)
    # Youzi tape ignition: launch 5d first ZT OR (vol burst >= 2.2x AND day0_3 rank <= 2)
    r24["youzi_ignition"] = ((r24["zt_in_launch5"] >= 1) | ((r24["max_vratio_l5"] >= 2.2) & (r24["day0_3_rank"] <= 2))).astype(int)
    r24["has_event_or_clear"] = ((r24["any_fund_event"] == 1) | (r24["chip_clear_90d"] == 1)).astype(int)

    # Summarize Tape Ignition Profile by leader_type
    prof = {}
    for lt in ["新弹性龙头逆袭", "老龙头续强", "赛道普通同行"]:
        s = r24[r24["leader_type"] == lt]
        prof[lt] = {
            "n": int(len(s)),
            "med_amt20_yi": round(float(s["amt20_pre_yi"].median()), 2),
            "pct_low_crowding": round(float(s["is_low_crowding"].mean() * 100), 1),
            "pct_broker_blindspot": round(float(s["is_broker_blindspot"].mean() * 100), 1),
            "pct_chip_clear_90d": round(float(s["chip_clear_90d"].mean() * 100), 1),
            "pct_has_2b_pre120": round(float(s["has_2b_pre120"].mean() * 100), 1),
            "med_max_vratio_l5": round(float(s["max_vratio_l5"].median()), 2),
            "pct_vburst_ge2_5": round(float((s["max_vratio_l5"] >= 2.5).mean() * 100), 1),
            "pct_day0_3_top2": round(float((s["day0_3_rank"] <= 2).mean() * 100), 1),
            "pct_youzi_ignition": round(float(s["youzi_ignition"].mean() * 100), 1),
            "med_first_zt_off": round(float(s["first_zt_off"].median()), 1) if s["first_zt_off"].notna().any() else None,
            "pct_zt_within_15d": round(float(s["first_zt_off"].notna().mean() * 100), 1),
        }

    # Test Stepwise Resonance Matrix (Low Crowding / Blindspot / Chip-Clear+Event / Youzi Ignition)
    combos = {
        "0_all_baseline": pd.Series(True, index=r24.index),
        "1_low_crowding_only": r24["is_low_crowding"] == 1,
        "2_blindspot_only": r24["is_broker_blindspot"] == 1,
        "3_chip_clear_only": r24["chip_clear_90d"] == 1,
        "4_youzi_ignition_only": r24["youzi_ignition"] == 1,
        "5_low_crowd_X_youzi": (r24["is_low_crowding"] == 1) & (r24["youzi_ignition"] == 1),
        "6_blindspot_X_youzi": (r24["is_broker_blindspot"] == 1) & (r24["youzi_ignition"] == 1),
        "7_chip_clear_X_youzi": (r24["chip_clear_90d"] == 1) & (r24["youzi_ignition"] == 1),
        "8_low_crowd_X_event_or_clear_X_youzi": (r24["is_low_crowding"] == 1) & (r24["has_event_or_clear"] == 1) & (r24["youzi_ignition"] == 1),
        "9_low_crowd_X_blindspot_X_youzi": (r24["is_low_crowding"] == 1) & (r24["is_broker_blindspot"] == 1) & (r24["youzi_ignition"] == 1),
        "10_quad_low_crowd_blind_event_youzi": (r24["is_low_crowding"] == 1) & (r24["is_broker_blindspot"] == 1) & (r24["has_event_or_clear"] == 1) & (r24["youzi_ignition"] == 1),
        "11_anti_crowded_old_no_ignition": (r24["mcap_rank"] <= 2) & (r24["youzi_ignition"] == 0),
    }
    matrix = {}
    for name, mask in combos.items():
        s = r24[mask]
        matrix[name] = {
            "n": int(len(s)),
            "top2_rate_pct": round(float(s["role"].isin(["top1", "top2"]).mean() * 100), 1),
            "new_leader_rate_pct": round(float((s["leader_type"] == "新弹性龙头逆袭").mean() * 100), 1),
            "med_excess_pp": round(float(s["excess_med_pp"].median()), 2),
            "mean_excess_pp": round(float(s["excess_med_pp"].mean()), 2),
            "med_ret_pct": round(float(s["stock_ret_pct"].median()), 2),
            "pct_beat_med_ge20pp": round(float((s["excess_med_pp"] >= 20).mean() * 100), 1),
        }

    # Group split of the core resonance (5_low_crowd_X_youzi vs baseline)
    grp_res = {}
    for g, gdf in r24.groupby("group"):
        s_y = gdf[(gdf["is_low_crowding"] == 1) & (gdf["youzi_ignition"] == 1)]
        s_o = gdf[gdf["mcap_rank"] <= 2]
        grp_res[g] = {
            "low_crowd_youzi_n": int(len(s_y)),
            "low_crowd_youzi_new_rate": round(float((s_y["leader_type"] == "新弹性龙头逆袭").mean() * 100), 1) if len(s_y) else None,
            "low_crowd_youzi_mean_exc_pp": round(float(s_y["excess_med_pp"].mean()), 2) if len(s_y) else None,
            "big_old_leader_n": int(len(s_o)),
            "big_old_leader_top2_rate": round(float(s_o["role"].isin(["top1", "top2"]).mean() * 100), 1) if len(s_o) else None,
            "big_old_leader_mean_exc_pp": round(float(s_o["excess_med_pp"].mean()), 2) if len(s_o) else None,
        }

    out = {"tape_profile": prof, "resonance_matrix": matrix, "by_group_low_crowd_youzi_vs_big_old": grp_res}
    r24.to_parquet(OUT_DIR / "wave_stock_full_features_2024_2026.parquet", index=False)
    with open(OUT_DIR / "step5_youzi_resonance.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
