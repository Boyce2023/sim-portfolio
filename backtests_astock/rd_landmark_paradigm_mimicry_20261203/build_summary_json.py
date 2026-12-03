#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_summary_json.py — Compute and persist canonical summary.json directly from verified CSVs.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"

from landmark_paradigm_radar import run_radar, load_indices


def sim_stats(tdf, hs300, ret_col="net030_pct", exit_col="exit_date", reason_col="exit_reason"):
    if len(tdf) == 0:
        return {"n": 0}
    t = tdf[tdf[ret_col].notna()].sort_values(["entry_date", "code"]).copy()
    if len(t) == 0:
        return {"n": 0}
    rets = t[ret_col].values
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 1e-9 else (99.0 if len(wins) > 0 else 0.0)
    ex_arr = [
        r[ret_col] - (hs300[r[exit_col]] / hs300[r["signal_date"]] - 1.0) * 100.0
        for _, r in t.iterrows() if r["signal_date"] in hs300 and r[exit_col] in hs300
    ]
    by_d = t.groupby("entry_date")[ret_col].mean().sort_index()
    eq_ew = np.cumprod(1.0 + by_d.values / 100.0)
    pk_ew = np.maximum.accumulate(np.insert(eq_ew, 0, 1.0))[1:]
    mdd_ew = float(np.max((pk_ew - eq_ew) / pk_ew) * 100.0)

    slot_trades = []
    free_date = ""
    can_same = True
    for _, r in t.sort_values(["entry_date", "amt_yi" if "amt_yi" in t.columns else "code"], ascending=[True, False]).iterrows():
        ed = r["entry_date"]
        if (ed > free_date) or (can_same and ed == free_date):
            slot_trades.append(r)
            free_date = r[exit_col]
            can_same = ("open" in str(r[reason_col]).lower() or "dev95" in str(r[reason_col]).lower())
    st_df = pd.DataFrame(slot_trades)
    eq_ss = np.cumprod(1.0 + st_df[ret_col].values / 100.0)
    pk_ss = np.maximum.accumulate(np.insert(eq_ss, 0, 1.0))[1:]
    mdd_ss = float(np.max((pk_ss - eq_ss) / pk_ss) * 100.0)

    d_min, d_max = t["signal_date"].min(), t[exit_col].max()
    hs_p = (hs300[d_max] / hs300[d_min] - 1.0) * 100.0 if (d_min in hs300 and d_max in hs300) else np.nan
    return {
        "n": int(len(t)), "days": int(len(by_d)),
        "win_pct": round(float((rets > 0).mean() * 100.0), 1),
        "avg_net030_pct": round(float(rets.mean()), 2),
        "med_net030_pct": round(float(np.median(rets)), 2),
        "avg_net060_pct": round(float((rets - 0.30).mean()), 2),
        "profit_factor": round(pf, 2),
        "avg_ex_hs300_per_trade_pct": round(float(np.mean(ex_arr)), 2) if ex_arr else None,
        "ew_mult": round(float(eq_ew[-1]), 3),
        "ew_mdd_pct": round(mdd_ew, 2),
        "single_slot_n": int(len(st_df)),
        "single_slot_win_pct": round(float((st_df[ret_col] > 0).mean() * 100.0), 1),
        "single_slot_mult": round(float(eq_ss[-1]), 3),
        "single_slot_mdd_pct": round(mdd_ss, 2),
        "hs300_period_pct": round(hs_p, 2) if not np.isnan(hs_p) else None,
        "ew_net_ex_hs300_pp": round((float(eq_ew[-1]) - 1.0) * 100.0 - hs_p, 1) if not np.isnan(hs_p) else None,
        "single_slot_net_ex_hs300_pp": round((float(eq_ss[-1]) - 1.0) * 100.0 - hs_p, 1) if not np.isnan(hs_p) else None,
    }


def main():
    idx_maps = load_indices()
    hs300 = idx_maps["sh000300"]
    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    all_dates = sorted(df["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    tr_a = pd.read_csv(f"{OUT}/strategy_a_5b_trades_2026.csv", dtype={"code": str}).sort_values("entry_date").reset_index(drop=True)
    tr_b = pd.read_csv(f"{OUT}/strategy_b15_trades_2026.csv", dtype={"code": str}).sort_values("entry_date").reset_index(drop=True)
    tr_c = pd.read_csv(f"{OUT}/strategy_c_d4_trades_2026.csv", dtype={"code": str}).sort_values("entry_date").reset_index(drop=True)

    # Recompute Strategy A switch subset
    hist_mkt, hist_all = {"SH": [], "SZ": []}, []
    mkt_on, mkt_off_idx = {"SH": False, "SZ": False}, {"SH": -999, "SZ": -999}
    kept_a = []
    for _, r in tr_a.iterrows():
        ed, m = r["entry_date"], r["mkt"]
        ei = date_pos[ed]
        s_m = [x for x in hist_mkt[m] if x[0] < ed]
        s_a = [x for x in hist_all if x[0] < ed]
        if len(s_m) >= 2:
            l2, l3 = s_m[-2:], s_m[-3:]
            reg_spike = (len(l3) >= 2 and sum(x[2] for x in l3) >= 2)
            loss_streak = (l2[0][1] < 0 and l2[1][1] < 0) or (len(l3) >= 3 and sum(1 for x in l3 if x[1] > 0) <= 1 and np.mean([x[1] for x in l3]) < 0)
            if mkt_on[m]:
                if reg_spike or loss_streak:
                    mkt_on[m] = False; mkt_off_idx[m] = ei
            else:
                if (not reg_spike) and (l2[-1][2] == 0) and (np.mean([x[1] for x in l2]) > 3.0) and (l2[-1][1] > 0):
                    mkt_on[m] = True
                elif (not reg_spike) and (ei - mkt_off_idx[m] >= 15) and len(s_a) >= 4 and sum(1 for x in s_a[-4:] if x[1] > 0) >= 3 and np.mean([x[1] for x in s_a[-4:]]) > 4.0:
                    mkt_on[m] = True
        take = mkt_on[m] and (r["reg_any_flag"] == 0)
        if pd.notna(r["net030_pct"]) and r["exit_date"] is not None:
            hist_mkt[m].append((r["exit_date"], float(r["net030_pct"]), int(r["reg_any_flag"])))
            hist_all.append((r["exit_date"], float(r["net030_pct"]), int(r["reg_any_flag"])))
        if take:
            kept_a.append(r)
    a_sw = pd.DataFrame(kept_a)

    # Recompute Strategy B switch subset
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    df_s = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    df_s["zt_cnt_25d"] = df_s.groupby("ticker", sort=False)["is_zt"].transform(lambda s: s.rolling(25, min_periods=1).sum())
    lm_b = df_s[(df_s["date_str"] >= "2026-01-01") & (~df_s["code"].isin(st_u)) & (~df_s["code"].str.startswith(("30", "68"))) & (df_s["zt_cnt_25d"] >= 4) & (df_s["amt20_yi"] >= 15.0) & (df_s["ret_40d"] >= 1.00) & (df_s["adj_close"] >= df_s["ma20"])]
    lm_b_cnt = lm_b.groupby("date_str")["code"].count().to_dict()
    hist_b, b_on_state, kept_b = [], False, []
    for _, r in tr_b.iterrows():
        ed, sd = r["entry_date"], r["signal_date"]
        has_lm = lm_b_cnt.get(sd, 0) >= 1
        sb = [x[1] for x in hist_b if x[0] < ed]
        if not has_lm:
            b_on_state = False
        else:
            if not b_on_state:
                if len(sb) == 0 or (len(sb) >= 1 and sb[-1] > 5.0) or (len(sb) >= 2 and np.mean(sb[-2:]) > 2.0):
                    b_on_state = True
            else:
                if len(sb) >= 2 and sb[-1] < 0 and sb[-2] < 0:
                    b_on_state = False
        if pd.notna(r["net030_pct"]) and r["exit_date"] is not None:
            hist_b.append((r["exit_date"], float(r["net030_pct"])))
        if b_on_state:
            kept_b.append(r)
    b_sw = pd.DataFrame(kept_b)

    radar = run_radar("2026-12-02")

    summary = {
        "data_as_of_date": "2026-12-02",
        "strategy_a_5board": {
            "2026_01_06_all": sim_stats(tr_a[tr_a["entry_date"] < "2026-07-01"], hs300),
            "2026_07_12_all_noswitch": sim_stats(tr_a[tr_a["entry_date"] >= "2026-07-01"], hs300),
            "2026_07_12_sh": sim_stats(tr_a[(tr_a["entry_date"] >= "2026-07-01") & (tr_a["mkt"] == "SH")], hs300),
            "2026_07_12_sz": sim_stats(tr_a[(tr_a["entry_date"] >= "2026-07-01") & (tr_a["mkt"] == "SZ")], hs300),
            "2026_10_12_sh": sim_stats(tr_a[(tr_a["entry_date"] >= "2026-10-01") & (tr_a["mkt"] == "SH")], hs300),
            "2026_10_12_sz": sim_stats(tr_a[(tr_a["entry_date"] >= "2026-10-01") & (tr_a["mkt"] == "SZ")], hs300),
            "2026_07_12_with_switch": sim_stats(a_sw[a_sw["entry_date"] >= "2026-07-01"], hs300),
            "2026_10_12_with_switch": sim_stats(a_sw[a_sw["entry_date"] >= "2026-10-01"], hs300),
            "2026_full_noswitch": sim_stats(tr_a, hs300),
            "2026_full_with_switch": sim_stats(a_sw, hs300),
        },
        "strategy_b_monster_antinuc": {
            "2026_01_10_noswitch": sim_stats(tr_b[tr_b["entry_date"] < "2026-11-01"], hs300),
            "2026_11_12_noswitch": sim_stats(tr_b[tr_b["entry_date"] >= "2026-11-01"], hs300),
            "2026_11_12_with_switch": sim_stats(b_sw[b_sw["entry_date"] >= "2026-11-01"], hs300),
            "2026_full_noswitch": sim_stats(tr_b, hs300),
            "2026_full_with_switch": sim_stats(b_sw, hs300),
        },
        "strategy_c_20cm_trend": {
            "2026_01_03_noswitch": sim_stats(tr_c[tr_c["entry_date"] < "2026-04-01"], hs300),
            "2026_04_06_noswitch": sim_stats(tr_c[(tr_c["entry_date"] >= "2026-04-01") & (tr_c["entry_date"] <= "2026-06-30")], hs300),
            "2026_07_10_noswitch": sim_stats(tr_c[(tr_c["entry_date"] >= "2026-07-01") & (tr_c["entry_date"] <= "2026-10-31")], hs300),
            "2026_11_12_noswitch": sim_stats(tr_c[tr_c["entry_date"] >= "2026-11-01"], hs300),
            "2026_full_noswitch": sim_stats(tr_c, hs300),
        },
        "live_radar_20261202": radar,
    }
    with open(f"{OUT}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved summary.json successfully. Radar status:")
    for k, v in radar["switches"].items():
        print(" ", k, "->", v["status"])


if __name__ == "__main__":
    main()
