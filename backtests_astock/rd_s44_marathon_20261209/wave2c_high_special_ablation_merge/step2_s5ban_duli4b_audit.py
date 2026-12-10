#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s5ban_duli4b_audit.py — 5Y s_5ban extraction, Wave 1B >=2.2T forensics & duli_4b A3/A4/reg audit."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2c_lib as w2c  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import dual_core_temp_radar as dctr  # noqa: E402
import step1b_extract_tier0 as st0  # noqa: E402


def build_mkt_turnover_features() -> pd.DataFrame:
    """Strict T-1 PIT market turnover & 20cm/10cm share table across 2021-2026."""
    cols = ["date", "code6", "is_st", "amt_yi", "is_zt", "streak"]
    sfc = pd.read_parquet(w2c.SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    is_20 = sfc["code6"].str.startswith(("300", "301", "688", "689"))
    sfc["amt_20"] = np.where(is_20, sfc["amt_yi"], 0.0)
    sfc["zt_20"] = np.where(is_20 & sfc["is_zt"].astype(bool), 1, 0)
    sfc["zt_10"] = np.where(sfc["code6"].str.startswith(("00", "60")) & sfc["is_zt"].astype(bool) & (~sfc["is_st"].astype(bool)), 1, 0)

    m = sfc.groupby("date", sort=True).agg(
        mkt_amt_yi=("amt_yi", "sum"),
        amt_20_yi=("amt_20", "sum"),
        zt_20_cnt=("zt_20", "sum"),
        zt_10_cnt=("zt_10", "sum"),
    ).reset_index()
    m["mkt_t"] = m["mkt_amt_yi"] / 10000.0
    m["share_20cm%"] = m["amt_20_yi"] / m["mkt_amt_yi"].clip(lower=1.0) * 100.0
    m["ma60"] = m["mkt_t"].rolling(60, min_periods=20).mean()
    m["ma60_ratio"] = m["mkt_t"] / m["ma60"]
    vals = m["mkt_t"].to_numpy(float)
    pct250 = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if i >= 59:
            w = vals[max(0, i - 249) : i + 1]
            pct250[i] = float(np.mean(w <= vals[i]))
    m["pct_250d"] = pct250
    return m.rename(columns={"date": "signal_date"})


def extract_5ban_5y() -> pd.DataFrame:
    """Extract all 2021-2026 s_5ban candidates using exact Tier-0 causal logic + PIT abn/real_turn."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "open", "high", "close", "adj_close", "qfq_factor",
        "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "lock_top10_pct",
        "is_zt", "is_yizi", "is_dt", "streak", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
    ]
    sfc = pd.read_parquet(w2c.SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sub = sfc[sfc["mkt"].isin(["SH10", "SZ10"])].copy()
    c5_codes = sub.loc[(sub["date"] >= "2021-01-01") & (sub["streak"] >= 5) & (~sub["is_st"]), "code6"].unique()
    sub = sub[sub["code6"].isin(c5_codes)]
    idx_maps = dctr._load_indices()
    resets_map = dctr._load_severe_resets("2026-12-08")

    rows: list[dict[str, Any]] = []
    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates, names, mkts = g["date"].to_numpy(), g["name"].to_numpy(), g["mkt"].to_numpy()
        opens, highs, closes = g["open"].to_numpy(float), g["high"].to_numpy(float), g["close"].to_numpy(float)
        adj_c, qfs, open_rets = g["adj_close"].to_numpy(float), g["qfq_factor"].to_numpy(float), g["open_ret"].to_numpy(float)
        amts, rfm = g["amt_yi"].to_numpy(float), g["real_free_mcap_yi"].to_numpy(float)
        t_nom, locks = g["turn_pct"].to_numpy(float), g["lock_top10_pct"].to_numpy(float)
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
                    max_run = cur_run = 0
                    for b in yz5:
                        cur_run = (cur_run + 1) if b else 0
                        max_run = max(max_run, cur_run)
                    reg_flag = int(dctr._reg_veto_row(int(risk10[sig_idx]), int(let10[sig_idx]), int(halt10[sig_idx]), bool(zdjk[sig_idx])))
                    rt_val = (amts[sig_idx] / rfm[sig_idx] * 100.0) if (np.isfinite(rfm[sig_idx]) and rfm[sig_idx] > 0) else t_nom[sig_idx]
                    rows.append({
                        "code6": c6, "name": str(names[sig_idx]), "mkt": ex_short,
                        "signal_date": str(dates[sig_idx])[:10], "buy_date": str(dates[entry_idx])[:10],
                        "exit_date": str(dates[x_idx])[:10], "exit_hhmm": 925 if (hit and ("DEV95" in hit[3] or "defer" in hit[3])) else 1500,
                        "exit_reason": hit[3] if hit else "Pending_MTM", "is_settled": hit is not None,
                        "sig_streak": int(streaks[sig_idx]), "yizi_cnt_5b": int(yz5.sum()), "yizi_max_run_5b": max_run,
                        "entry_gap_pct": round(float(open_rets[entry_idx] * 100.0), 2),
                        "amt_yi_sig": round(float(amts[sig_idx]), 2), "real_turn_sig": round(float(rt_val), 2),
                        "turn_pct_sig": round(float(t_nom[sig_idx]), 2), "lock_pct_sig": round(float(locks[sig_idx]), 2) if np.isfinite(locks[sig_idx]) else np.nan,
                        "reg_any_flag": reg_flag, "net_ret": float(net_030), "net_ret_080": float(net_080),
                        "mtm_pairs_json": json.dumps(segs30), "mtm_pairs_080_json": json.dumps(segs80),
                    })
                i = max(i + 1, end_walk)
            else:
                i += 1
    return pd.DataFrame(rows).sort_values(["buy_date", "amt_yi_sig", "code6"], ascending=[True, False, True]).reset_index(drop=True)


def attach_switch_and_abn(df5: pd.DataFrame, mkt_tab: pd.DataFrame) -> pd.DataFrame:
    tdf = df5.sort_values(["buy_date", "amt_yi_sig", "code6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
    hist: dict[str, list[tuple[str, float, int]]] = {"SZ": [], "SH": []}
    sw_all, sw_26 = [], []
    for r in tdf.itertuples(index=False):
        bdt, mk = r.buy_date, r.mkt
        for tag, hmap, out_l in [("all", hist, sw_all)]:
            settled = [x for x in sorted(hmap[mk], key=lambda x: x[0]) if x[0] < bdt]
            sub_m = settled[-3:]
            if len(sub_m) < 2:
                on = False
            else:
                reg_c = sum(x[2] for x in sub_m)
                l2 = sub_m[-2:]
                loss2 = all(x[1] < 0 for x in l2)
                loss3 = len(sub_m) == 3 and sum(1 for x in sub_m if x[1] > 0) <= 1 and float(np.mean([x[1] for x in sub_m])) < 0
                on = not (reg_c >= 2 or loss2 or loss3)
            out_l.append(bool(on))
        if r.is_settled:
            hist[mk].append((r.exit_date, float(r.net_ret), int(r.reg_any_flag)))

    # Also compute exact 2026-only switch state to match step1b_extract_tier0
    hist26: dict[str, list[tuple[str, float, int]]] = {"SZ": [], "SH": []}
    for r in tdf.itertuples(index=False):
        if r.buy_date < "2026-01-01":
            sw_26.append(False)
            continue
        bdt, mk = r.buy_date, r.mkt
        settled = [x for x in sorted(hist26[mk], key=lambda x: x[0]) if x[0] < bdt]
        sub_m = settled[-3:]
        if len(sub_m) < 2:
            on = False
        else:
            reg_c = sum(x[2] for x in sub_m)
            l2 = sub_m[-2:]
            loss2 = all(x[1] < 0 for x in l2)
            loss3 = len(sub_m) == 3 and sum(1 for x in sub_m if x[1] > 0) <= 1 and float(np.mean([x[1] for x in sub_m])) < 0
            on = not (reg_c >= 2 or loss2 or loss3)
        sw_26.append(bool(on))
        if r.is_settled:
            hist26[mk].append((r.exit_date, float(r.net_ret), int(r.reg_any_flag)))

    tdf["sw_5y"] = sw_all
    tdf["sw_26"] = sw_26
    abn = w1c.compute_pit_abn_for_pairs(list(zip(tdf["signal_date"], tdf["code6"])))
    tdf = tdf.merge(abn, left_on=["signal_date", "code6"], right_on=["sig_date", "code6"], how="left")
    tdf = tdf.merge(mkt_tab[["signal_date", "mkt_t", "share_20cm%", "zt_20_cnt", "zt_10_cnt", "ma60_ratio", "pct_250d"]], on="signal_date", how="left")
    return tdf


def summarize_subset(df: pd.DataFrame, ret_col: str = "net_ret_080", name: str = "") -> dict[str, Any]:
    if df.empty:
        return {"name": name, "n": 0, "wr%": 0.0, "avg%": 0.0, "med%": 0.0, "bl7%": 0.0, "nav_x": 1.0, "ex3_x": 1.0}
    r = df[ret_col].to_numpy(float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {"name": name, "n": 0, "wr%": 0.0, "avg%": 0.0, "med%": 0.0, "bl7%": 0.0, "nav_x": 1.0, "ex3_x": 1.0}
    ex3 = float(np.prod(1.0 + np.sort(r)[:-3])) if len(r) > 3 else 1.0
    return {
        "name": name, "n": int(len(r)), "wr%": round(float((r > 0).mean() * 100), 1),
        "avg%": round(float(r.mean() * 100), 2), "med%": round(float(np.median(r) * 100), 2),
        "bl7%": round(float((r <= -0.07).mean() * 100), 1),
        "nav_x": round(float(np.prod(1.0 + r)), 2), "ex3_x": round(ex3, 2),
    }


def audit_duli4b() -> tuple[pd.DataFrame, pd.DataFrame]:
    d4 = pd.read_parquet(w2c.SIM / "backtests_astock/rd_volume_all11_20261209/duli_4b_volume_pit.parquet")
    d4["date"] = d4["date"].astype(str).str[:10]
    d4["code6"] = d4["code6"].astype(str).str.zfill(6)
    abn = w1c.compute_pit_abn_for_pairs(list(zip(d4["date"], d4["code6"])))
    d4 = d4.drop(columns=[c for c in abn.columns if c in d4.columns and c != "code6"], errors="ignore")
    d4 = d4.merge(abn, left_on=["date", "code6"], right_on=["sig_date", "code6"], how="left")
    # Convert 15bps zt_ride_net15 and t1_cl_ret to 80bps / 30bps exact PIT
    d4["ret_t1_80"] = d4["t1_cl_ret"] / 100.0 - 0.0080
    d4["ret_t1_30"] = d4["t1_cl_ret"] / 100.0 - 0.0030
    d4["ret_ztr_80"] = (d4["zt_ride_net15"] / 100.0 + 0.0015) - 0.0080
    d4["ret_ztr_30"] = (d4["zt_ride_net15"] / 100.0 + 0.0015) - 0.0030

    base = (d4["op_ret"] < 5.0) & (d4["hi_ret"] < 9.5)
    green = base & (d4["cl_ret"] < 0.0)
    clean_base = (d4["zdjk_active"].fillna(False) == False) & (d4["reg_letter_10d"].fillna(0) == 0)
    a34 = (d4["space_10d100_t1"].fillna(100.0) > 0.0) & (d4["space_30d200_t1"].fillna(200.0) > 15.0)
    rt40 = d4["real_turn"].fillna(0.0) >= 40.0

    filters = [
        ("D4B_Base_AllBreak", base),
        ("D4B_Base_Green", green),
        ("D4B_Green_NoZDJK_NoLet", green & clean_base),
        ("D4B_Green_NoZDJK_NoLet_A34", green & clean_base & a34),
        ("D4B_Green_RT40_Prod", green & rt40),
        ("D4B_Green_RT40_NoLet_ZDJK", green & rt40 & clean_base),
        ("D4B_Green_RT40_NoLet_ZDJK_A34", green & rt40 & clean_base & a34),
        ("D4B_AllBreak_RT40_NoLet_ZDJK_A34", base & rt40 & clean_base & a34),
    ]
    periods = [
        ("P_21_25", "2021-01-01", "2025-12-31"),
        ("P_2025", "2025-01-01", "2025-12-31"),
        ("P_26a_0109", "2026-01-01", "2026-09-30"),
        ("P_2026_ALL", "2026-01-01", "2026-12-08"),
        ("P_26b_1015plus", "2026-10-15", "2026-12-08"),
    ]
    rows = []
    for fnm, fm in filters:
        for pnm, lo, hi in periods:
            sub = d4[fm & (d4["date"] >= lo) & (d4["date"] <= hi)].copy()
            # Also top1 per day by real_turn
            top1 = sub.sort_values(["date", "real_turn", "code6"], ascending=[True, False, True]).drop_duplicates("date")
            for rc_nm, rc in [("T1_80", "ret_t1_80"), ("ZTR_80", "ret_ztr_80")]:
                s_all = summarize_subset(sub, rc, f"{fnm}|{pnm}|{rc_nm}|ALL")
                s_top = summarize_subset(top1, rc, f"{fnm}|{pnm}|{rc_nm}|TOP1")
                s_all.update({"filter": fnm, "period": pnm, "exit": rc_nm, "sel": "ALL"})
                s_top.update({"filter": fnm, "period": pnm, "exit": rc_nm, "sel": "TOP1"})
                rows.extend([s_all, s_top])
    return d4, pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    mkt_tab = build_mkt_turnover_features()
    df5_raw = extract_5ban_5y()
    df5 = attach_switch_and_abn(df5_raw, mkt_tab)
    df5.to_parquet(w2c.CACHE_DIR / "s5ban_5y_enriched.parquet", index=False)

    # 1. Verify 2026 parity vs s41 df_5b (76 rows)
    enr = pickle.load(open(w2c.W1C_DIR / "_cache/s41_enriched_with_abn.pkl", "rb"))
    d5_26 = df5[(df5["buy_date"] >= "2026-01-01") & (df5["buy_date"] <= "2026-12-04")].copy()
    print(f"[5ban 2026 parity] extracted={len(d5_26)} vs s41 df_5b={len(enr['df_5b'])}")

    # 2. Dissect Wave 1B >=2.2T 6 trades + plateau 1.8T..3.0T
    df5["act_sz_26"] = (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"]
    df5["act_a10_26"] = (df5["reg_any_flag"] == 0) & df5["sw_26"]
    df5["act_sz_5y"] = (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_5y"]
    w1b_6 = df5[(df5["buy_date"] >= "2026-01-01") & df5["act_sz_26"] & (df5["mkt_t"] >= 2.2)]
    w1b_6.to_csv(w2c.OUT_DIR / "step2_s5ban_w1b_6trades.csv", index=False)
    print("\n=== Wave 1B s_5ban act_sz >= 2.2T (6 trades) ===")
    cols6 = ["signal_date", "buy_date", "code6", "name", "mkt_t", "share_20cm%", "zt_20_cnt", "zt_10_cnt", "sig_streak", "yizi_max_run_5b", "space_10d100_t1", "space_30d200_t1", "reg_risk_10d", "real_turn_sig", "net_ret_080"]
    print(w1b_6[cols6].to_string(index=False))

    reg_rows = []
    subsets = [
        ("26_ActSZ", df5[(df5["buy_date"] >= "2026-01-01") & df5["act_sz_26"]]),
        ("26_ActSZ_YiziLE2", df5[(df5["buy_date"] >= "2026-01-01") & df5["act_sz_26"] & (df5["yizi_max_run_5b"] <= 2)]),
        ("26_ActSZ_JulPlus", df5[(df5["buy_date"] >= "2026-07-01") & df5["act_sz_26"]]),
        ("26_ActAll10", df5[(df5["buy_date"] >= "2026-01-01") & df5["act_a10_26"]]),
        ("26_RawAll_Reg0", df5[(df5["buy_date"] >= "2026-01-01") & (df5["reg_any_flag"] == 0)]),
        ("5Y_SZ_Reg0", df5[(df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0)]),
        ("5Y_ActSZ", df5[df5["act_sz_5y"]]),
        ("5Y_All_Reg0", df5[df5["reg_any_flag"] == 0]),
    ]
    for snm, sdf in subsets:
        for thr in (1.5, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0):
            for tag, m in [(f"ge_{thr}T", sdf["mkt_t"] >= thr), (f"lt_{thr}T", sdf["mkt_t"] < thr)]:
                r = summarize_subset(sdf[m], "net_ret_080", f"{snm}|{tag}")
                r.update({"subset": snm, "bucket": tag})
                reg_rows.append(r)
        for tag, m in [("pct250_ge75", sdf["pct_250d"] >= 0.75), ("pct250_lt75", sdf["pct_250d"] < 0.75),
                       ("ma60_ge110", sdf["ma60_ratio"] >= 1.10), ("ma60_lt110", sdf["ma60_ratio"] < 1.10)]:
            r = summarize_subset(sdf[m], "net_ret_080", f"{snm}|{tag}")
            r.update({"subset": snm, "bucket": tag})
            reg_rows.append(r)
    pd.DataFrame(reg_rows).to_csv(w2c.OUT_DIR / "step2_s5ban_regime_plateau.csv", index=False)

    # 3. Check s_5ban with zdjk + reg_letter + A3 + A4 + real_turn >= 40% across 21-25, 2026, 2026.10.15+
    s5_rows = []
    c_clean = (df5["zdjk_active"].fillna(False) == False) & (df5["reg_letter_10d"].fillna(0) == 0)
    c_a34 = (df5["space_10d100_t1"].fillna(100.0) > 0.0) & (df5["space_30d200_t1"].fillna(200.0) > 15.0)
    c_rt40 = df5["real_turn_sig"].fillna(0.0) >= 40.0
    c_yz2 = df5["yizi_max_run_5b"] <= 2
    for fnm, fm in [
        ("5B_SZ_Raw", df5["mkt"] == "SZ"),
        ("5B_SZ_Reg0", (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0)),
        ("5B_SZ_Sw26_Yz2", df5["act_sz_26"] & c_yz2),
        ("5B_SZ_Clean_A34_Yz2", (df5["mkt"] == "SZ") & c_clean & c_a34 & c_yz2),
        ("5B_SZ_Clean_A34_RT40_Yz2", (df5["mkt"] == "SZ") & c_clean & c_a34 & c_rt40 & c_yz2),
        ("5B_All_Clean_A34_Yz2", c_clean & c_a34 & c_yz2),
        ("5B_All_Clean_A34_RT40_Yz2", c_clean & c_a34 & c_rt40 & c_yz2),
    ]:
        for pnm, lo, hi in [("P_21_25", "2021-01-01", "2025-12-31"), ("P_2026", "2026-01-01", "2026-12-08"), ("P_26b_1015plus", "2026-10-15", "2026-12-08")]:
            r = summarize_subset(df5[fm & (df5["buy_date"] >= lo) & (df5["buy_date"] <= hi)], "net_ret_080", f"{fnm}|{pnm}")
            r.update({"filter": fnm, "period": pnm})
            s5_rows.append(r)
    pd.DataFrame(s5_rows).to_csv(w2c.OUT_DIR / "step2_s5ban_filter_periods.csv", index=False)

    d4, d4_res = audit_duli4b()
    d4.to_parquet(w2c.CACHE_DIR / "duli4b_with_abn.parquet", index=False)
    d4_res.to_csv(w2c.OUT_DIR / "step2_duli4b_filter_periods.csv", index=False)
    print(f"[step2 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
