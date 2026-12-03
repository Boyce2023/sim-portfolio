#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_fiveboard_and_reg_forensics.py
1. Full 2026 5-board episode scan (2026-01-01..2026-12-02) cross-checked vs merged_final.csv.
2. Exact SH vs SZ monthly/weekly 5-board performance + regulatory notice / ZDJK / halt timeline.
3. Detailed forensic check of Oct-Dec 2026 5+ board episodes (why SH died and SZ stayed explosive).
4. Theme & prototype clustering for Phase 1/2/3 landmark winners and their followers.
"""
import json
import math
import os
import sqlite3
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
DOC5 = "/Users/huaichuaibeimeng/claude-projects/docs/90_内部_给Claude读/astock/五板策略明细/merged_final.csv"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"


def load_indices():
    idx_d = json.load(open(f"{BASE}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"))
    # Map date -> close for sh000002, sz399107, sh000300
    out = {}
    for k in ["sh000002", "sz399107", "sh000300"]:
        mp = {}
        for item in idx_d.get(k, []):
            # check format: dict or list
            pass
        if isinstance(idx_d.get(k), dict):
            mp = {dt: float(v) for dt, v in idx_d[k].items()}
        elif isinstance(idx_d.get(k), list):
            for row in idx_d[k]:
                if isinstance(row, (list, tuple)):
                    mp[str(row[0])[:10]] = float(row[2]) if len(row) > 2 else float(row[1])
                elif isinstance(row, dict):
                    mp[str(row.get("date"))[:10]] = float(row.get("close"))
        out[k] = mp
    return out


def calc_95_line(bars_up_to_frozen, idx_map, frozen_date):
    idx_prev = idx_map.get(frozen_date)
    if not idx_prev or len(bars_up_to_frozen) < 1:
        return None, None
    cands = []
    for b in bars_up_to_frozen[-10:]:
        bd, bc = b["date_str"], float(b["close"])
        ib = idx_map.get(bd)
        if not ib:
            continue
        # Note: if stock went ex-div in the last 10 days, adjusted close preserves actual return ratio
        # Using adj_close ratio or raw close? Standard 5-board script uses close (raw); we check if qfq_factor changed
        p95 = bc * (0.95 + idx_prev / ib)
        p100 = bc * (1.00 + idx_prev / ib)
        cands.append((p95, p100, bd))
    if not cands:
        return None, None
    cands.sort(key=lambda x: x[0])
    p95, p100, _ = cands[0]
    return math.ceil(p95 * 100.0 - 1e-8) / 100.0, round(p100, 2)


def build_five_board_episodes(df, idx_maps, name_map, st_u):
    # Pre-index by ticker
    all_dates = sorted(df["date_str"].unique())
    date_to_pos = {d: i for i, d in enumerate(all_dates)}

    # Group by ticker
    episodes = []
    for tk, g in df.groupby("ticker", sort=False):
        c6 = tk[:6]
        if not (c6.startswith("00") or c6.startswith("60")):
            continue
        if c6 in st_u:
            continue
        g = g.sort_values("date_str").reset_index(drop=True)
        # Find consecutive streak >= 5 episodes in 2026
        # Episode starts when streak reaches 5 (after being < 5) and continues while streak >= 5 (or if suspended/skipped)
        # Wait: matching README: when streak == 5 on day i, watch day i+1, i+2... until bought (non-yizi open <= +5.5%) or streak breaks!
        n = len(g)
        i = 0
        while i < n:
            d_i = g.loc[i, "date_str"]
            if d_i < "2026-01-01":
                i += 1
                continue
            if g.loc[i, "streak"] == 5:
                # Start of a >=5 board episode!
                five_date = d_i
                first_board_idx = max(0, i - 4)
                first_board_date = g.loc[first_board_idx, "date_str"]
                # Walk forward j = i + 1 .. while day j-1 was ZT (streak >= 5)
                j = i + 1
                entry_idx = None
                selected_sig_idx = None
                blocked_attempts = 0
                yizi_days = 0
                while j < n:
                    prev_row = g.loc[j - 1]
                    cur_row = g.loc[j]
                    # Check gap vs effective prev_close
                    prev_c_eff = float(prev_row["adj_close"]) * float(cur_row["qfq_factor"] if cur_row["qfq_factor"] else 1.0)
                    op = float(cur_row["open"])
                    gap = (op / prev_c_eff - 1.0) if prev_c_eff > 0 else 9.9
                    zt_eff = math.floor(prev_c_eff * 1.10 * 100.0 + 0.5) / 100.0
                    is_yizi = (op >= zt_eff - 0.005) and (float(cur_row["low"]) >= zt_eff - 0.005)
                    # Check if eligible entry: non-yizi and gap <= +5.5%
                    if (not is_yizi) and (gap <= 0.055 + 1e-8) and op > 0:
                        entry_idx = j
                        selected_sig_idx = j - 1
                        break
                    else:
                        if is_yizi:
                            yizi_days += 1
                        else:
                            blocked_attempts += 1
                        # Only continue watching if cur_row closes ZT (streak continues!)
                        if bool(cur_row["is_zt"]):
                            j += 1
                        else:
                            break
                # Advance i past the streak end so same wave doesn't re-trigger
                end_walk = entry_idx if entry_idx is not None else j
                while end_walk < n and g.loc[end_walk, "streak"] >= 5:
                    end_walk += 1

                mkt = "SH" if c6.startswith("60") else "SZ"
                idx_m = idx_maps["sh000002"] if mkt == "SH" else idx_maps["sz399107"]
                hs300 = idx_maps["sh000300"]

                ep = {
                    "code": c6,
                    "ticker": tk,
                    "name": name_map.get(c6, ""),
                    "mkt": mkt,
                    "first_board_date": first_board_date,
                    "five_date": five_date,
                    "selected_signal_date": g.loc[selected_sig_idx, "date_str"] if selected_sig_idx is not None else None,
                    "selected_height": int(g.loc[selected_sig_idx, "streak"]) if selected_sig_idx is not None else int(g.loc[j-1 if j-1>=0 else i, "streak"]),
                    "entry_date": g.loc[entry_idx, "date_str"] if entry_idx is not None else None,
                    "entry_open": float(g.loc[entry_idx, "open"]) if entry_idx is not None else None,
                    "entry_gap_pct": round((float(g.loc[entry_idx, "open"]) / (float(g.loc[selected_sig_idx, "adj_close"]) * float(g.loc[entry_idx, "qfq_factor"] or 1.0)) - 1.0) * 100.0, 2) if entry_idx is not None else None,
                    "entry_close_ret_pct": round(float(g.loc[entry_idx, "ret_1d"]) * 100, 2) if entry_idx is not None else None,
                    "entry_is_zt": bool(g.loc[entry_idx, "is_zt"]) if entry_idx is not None else None,
                    "sig_turn_pct": round(float(g.loc[selected_sig_idx, "turn"]) * 100, 2) if selected_sig_idx is not None else round(float(g.loc[i, "turn"]) * 100, 2),
                    "sig_float_mv_yi": round(float(g.loc[selected_sig_idx, "float_mv_yi"]), 1) if selected_sig_idx is not None else round(float(g.loc[i, "float_mv_yi"]), 1),
                    "yizi_blocked": yizi_days,
                    "highopen_blocked": blocked_attempts,
                }

                # Simulate exits if bought and enough bars exist
                if entry_idx is not None:
                    e_row = g.loc[entry_idx]
                    e_adj_open = float(e_row["adj_open"])
                    # Day 1 = entry_idx; Day 2..4 = entry_idx+1 .. entry_idx+3
                    # 1) Day4 close exit
                    d4_idx = entry_idx + 3
                    if d4_idx < n:
                        d4_row = g.loc[d4_idx]
                        gross_d4 = float(d4_row["adj_close"]) / e_adj_open - 1.0
                        ep["day4_exit_date"] = d4_row["date_str"]
                        ep["day4_net030_pct"] = round((gross_d4 - 0.003) * 100.0, 2)
                        # HS300 return over same dates (entry_date open->day4 close proxy: prev close to day4 close)
                        d_prev = g.loc[selected_sig_idx, "date_str"]
                        if d_prev in hs300 and d4_row["date_str"] in hs300:
                            ep["hs300_d4_pct"] = round((hs300[d4_row["date_str"]] / hs300[d_prev] - 1.0) * 100.0, 2)
                        else:
                            ep["hs300_d4_pct"] = None
                    else:
                        ep["day4_exit_date"] = None
                        ep["day4_net030_pct"] = None
                        ep["hs300_d4_pct"] = None

                    # 2) DEV95 Day 2..4 exit (check daily high >= p95 using frozen_date = k-1; sell at max(open, p95) if gap above p95 or hit intraday, else day 4 close!)
                    # Wait: also handle limit-down deferral or unbuyable check? Standard DEV95 sells at p95 if high >= p95 (or open if open >= p95), else day 4 close
                    dev95_ret = None
                    dev95_date = None
                    dev95_reason = None
                    for k in range(entry_idx + 1, min(n, entry_idx + 4)):
                        frz_d = g.loc[k - 1, "date_str"]
                        bars_frz = g.iloc[max(0, k - 15):k]
                        p95, p100 = calc_95_line(bars_frz.to_dict("records"), idx_m, frz_d)
                        cur_k = g.loc[k]
                        if p95 is not None and float(cur_k["high"]) >= p95 - 1e-6:
                            # If open >= p95, fill at open; else fill at p95 (convert to adj basis via cur_k qfq_factor)
                            fill_raw = max(float(cur_k["open"]), p95)
                            fill_adj = fill_raw / float(cur_k["qfq_factor"] or 1.0)
                            dev95_ret = fill_adj / e_adj_open - 1.0
                            dev95_date = cur_k["date_str"]
                            dev95_reason = f"Day{k - entry_idx + 1}_DEV95"
                            break
                    if dev95_ret is None and d4_idx < n:
                        d4_row = g.loc[d4_idx]
                        dev95_ret = float(d4_row["adj_close"]) / e_adj_open - 1.0
                        dev95_date = d4_row["date_str"]
                        dev95_reason = "Day4_Close"
                    if dev95_ret is not None:
                        ep["dev95_exit_date"] = dev95_date
                        ep["dev95_reason"] = dev95_reason
                        ep["dev95_net030_pct"] = round((dev95_ret - 0.003) * 100.0, 2)
                        d_prev = g.loc[selected_sig_idx, "date_str"]
                        if d_prev in hs300 and dev95_date in hs300:
                            ep["hs300_dev95_pct"] = round((hs300[dev95_date] / hs300[d_prev] - 1.0) * 100.0, 2)
                        else:
                            ep["hs300_dev95_pct"] = None
                    else:
                        ep["dev95_exit_date"] = None
                        ep["dev95_reason"] = "Open/Pending"
                        ep["dev95_net030_pct"] = None
                        ep["hs300_dev95_pct"] = None

                    # 3) Also check T+1..T+10 max gain (to see if it morphed into a monster!)
                    fut = g.iloc[entry_idx:min(n, entry_idx + 15)]
                    ep["max_15d_from_open_pct"] = round((float(fut["adj_high"].max()) / e_adj_open - 1.0) * 100.0, 2)
                    ep["d1_close_pct"] = round((float(e_row["adj_close"]) / e_adj_open - 1.0) * 100.0, 2)
                episodes.append(ep)
                i = max(i + 1, end_walk)
            else:
                i += 1
    return pd.DataFrame(episodes)


def attach_regulatory_signals(ep_df):
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    conn_n = sqlite3.connect(f"file:{BASE}/data/astock_news_5y_pit.db?mode=ro", uri=True)

    # Load all kpl/zdjk intervals
    zd_intervals = {}
    zd_dir = f"{BASE}/data/kpl/zdjk"
    for fn in sorted(os.listdir(zd_dir)):
        d = json.load(open(f"{zd_dir}/{fn}"))
        fdt = f"{fn[:4]}-{fn[4:6]}-{fn[6:8]}"
        for item in d.get("List", []):
            c6, nm, s_dt, e_dt = str(item[0]).zfill(6), item[1], item[2], item[3]
            zd_intervals.setdefault(c6, []).append((fdt, s_dt, e_dt))

    # Load severe_his
    sh_data = json.load(open(f"{BASE}/data/kpl/severe_his.json")).get("rows", [])
    halt_events = []
    for row in sh_data:
        if len(row) >= 19 and ("停牌核查" in str(row[2]) or "停牌核查" in str(row[12])):
            halt_events.append((str(row[0]).zfill(6), row[1], row[18], row[2]))

    # Check PIT regulatory notices before entry_date 09:25 (for each bought/unbought episode)
    risk_before = []
    sev_before = []
    halt_before = []
    news_reg_before = []
    zdjk_active = []
    for _, r in ep_df.iterrows():
        c6 = str(r["code"]).zfill(6)
        ed = r["entry_date"] if pd.notna(r["entry_date"]) else r["five_date"]
        cutoff = f"{ed} 09:25:00"
        # Look back 15 calendar days
        dt_start = (pd.Timestamp(ed) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
        rows = conn_c.execute(
            "SELECT substr(pub_datetime_cst,1,10), title FROM notices "
            "WHERE sec_code = ? AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
            (c6, dt_start, cutoff),
        ).fetchall()
        rk = sum(1 for _, t in rows if "风险提示" in t and ("交易" in t or "波动" in t))
        sv = sum(1 for _, t in rows if "严重异常波动" in t)
        ht = sum(1 for _, t in rows if "停牌核查" in t)
        risk_before.append(rk)
        sev_before.append(sv)
        halt_before.append(ht)

        # News regulatory letter
        nrows = conn_n.execute(
            "SELECT substr(pub_datetime_cst,1,10), title FROM news_pit "
            "WHERE pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "AND (title LIKE ? OR title LIKE ?) "
            "AND (title LIKE '%监管%' OR title LIKE '%重点监控%' OR title LIKE '%停牌核查%')",
            (dt_start, cutoff, f"%{r['name']}%", f"%{c6}%"),
        ).fetchall()
        news_reg_before.append(len(nrows))

        # ZDJK check (if ed >= start and ed <= end)
        z_hit = 0
        for fdt, s_dt, e_dt in zd_intervals.get(c6, []):
            if fdt <= ed and s_dt <= ed <= e_dt:
                z_hit = 1
                break
        zdjk_active.append(z_hit)

    conn_c.close()
    conn_n.close()

    ep_df["cninfo_risk15d"] = risk_before
    ep_df["cninfo_sev15d"] = sev_before
    ep_df["cninfo_halt15d"] = halt_before
    ep_df["news_reg15d"] = news_reg_before
    ep_df["zdjk_active"] = zdjk_active
    return ep_df


def main():
    idx_maps = load_indices()
    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    # Build name_map
    name_map = {}
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2026-01-01' GROUP BY sec_code HAVING MAX(pub_datetime_cst)"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_c.close()
    conn_z = sqlite3.connect(f"file:{BASE}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_z.execute("SELECT sec_code, sec_name FROM zt_micro_tape WHERE trade_date >= '2025-10-01' GROUP BY sec_code HAVING MAX(trade_date)"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_z.close()

    ep_df = build_five_board_episodes(df, idx_maps, name_map, st_u)
    ep_df = attach_regulatory_signals(ep_df)
    ep_df = ep_df.sort_values("five_date").reset_index(drop=True)
    ep_df.to_csv(f"{OUT}/all_2026_five_board_episodes.csv", index=False)

    print(f"=== 1. ALL 2026 >=5 BOARD EPISODES: {len(ep_df)} total, {ep_df['entry_date'].notna().sum()} bought ===")

    # Cross-check with merged_final.csv (July-Oct)
    m5 = pd.read_csv(DOC5)
    m5["code6"] = m5["code"].astype(str).str.zfill(6)
    bought = ep_df[ep_df["entry_date"].notna()].copy()
    print("\n=== 2. CROSS-CHECK VS merged_final.csv (36 episodes) ===")
    m5_keys = set(zip(m5["code6"], m5["five_date"]))
    ep_jul_oct = ep_df[(ep_df["five_date"] >= "2026-07-01") & (ep_df["five_date"] <= "2026-10-23")]
    ep_keys = set(zip(ep_jul_oct["code"], ep_jul_oct["five_date"]))
    print("In merged_final but not ep:", sorted(m5_keys - ep_keys))
    print("In ep(07-01..10-23) but not merged_final:", sorted(ep_keys - m5_keys))
    # Compare bought returns
    merged_cmp = pd.merge(
        m5[["code6", "name_current", "five_date", "entry_date", "DEV95_day2to4_net030_pct", "entry_day4_close_net030_pct"]],
        ep_df[["code", "five_date", "entry_date", "dev95_net030_pct", "day4_net030_pct"]],
        left_on=["code6", "five_date"], right_on=["code", "five_date"], how="inner"
    )
    merged_cmp["diff_dev95"] = (merged_cmp["DEV95_day2to4_net030_pct"] - merged_cmp["dev95_net030_pct"]).round(2)
    print("Matched rows:", len(merged_cmp), "max abs diff_dev95:", merged_cmp["diff_dev95"].abs().max())
    print(merged_cmp[merged_cmp["diff_dev95"].abs() > 1.0].to_string(index=False))

    # 3. Monthly & Market (SH vs SZ) breakdown across ALL 2026
    print("\n=== 3. 2026 5-BOARD MONTHLY & SH vs SZ BREAKDOWN (COMPLETED DEV95 TRADES) ===")
    comp = bought[bought["dev95_net030_pct"].notna()].copy()
    comp["ym"] = comp["entry_date"].str.slice(0, 7)
    comp["win"] = comp["dev95_net030_pct"] > 0
    comp["ex_hs300"] = comp["dev95_net030_pct"] - comp["hs300_dev95_pct"].fillna(0)
    grp = comp.groupby(["ym", "mkt"]).agg(
        n=("dev95_net030_pct", "count"),
        win_pct=("win", lambda s: round(s.mean() * 100, 1)),
        avg_ret=("dev95_net030_pct", lambda s: round(s.mean(), 2)),
        med_ret=("dev95_net030_pct", lambda s: round(s.median(), 2)),
        avg_ex300=("ex_hs300", lambda s: round(s.mean(), 2)),
        tot_mult=("dev95_net030_pct", lambda s: round(float(np.prod(1 + s / 100.0)), 3)),
        avg_risk15=("cninfo_risk15d", lambda s: round(s.mean(), 2)),
        n_reg_hit=("news_reg15d", lambda s: int((s > 0).sum())),
    ).reset_index()
    print(grp.to_string(index=False))

    # Period summary: Jan-Jun vs Jul-Sep vs Oct-Dec SH vs SZ
    print("\n=== 4. REGIME SUMMARY (DEV95, net030) ===")
    for label, cond in [
        ("2026-01..06 (Both)", comp["entry_date"] < "2026-07-01"),
        ("2026-07..09 (Both)", (comp["entry_date"] >= "2026-07-01") & (comp["entry_date"] < "2026-10-01")),
        ("2026-07..09 SH", (comp["entry_date"] >= "2026-07-01") & (comp["entry_date"] < "2026-10-01") & (comp["mkt"] == "SH")),
        ("2026-07..09 SZ", (comp["entry_date"] >= "2026-07-01") & (comp["entry_date"] < "2026-10-01") & (comp["mkt"] == "SZ")),
        ("2026-10..12 (Both)", comp["entry_date"] >= "2026-10-01"),
        ("2026-10..12 SH", (comp["entry_date"] >= "2026-10-01") & (comp["mkt"] == "SH")),
        ("2026-10..12 SZ", (comp["entry_date"] >= "2026-10-01") & (comp["mkt"] == "SZ")),
        ("2026-07..12 (Both)", comp["entry_date"] >= "2026-07-01"),
        ("2026-07..12 SZ", (comp["entry_date"] >= "2026-07-01") & (comp["mkt"] == "SZ")),
        ("2026-07..12 SH", (comp["entry_date"] >= "2026-07-01") & (comp["mkt"] == "SH")),
    ]:
        s = comp[cond]
        if len(s) == 0:
            continue
        mult = float(np.prod(1 + s["dev95_net030_pct"] / 100.0))
        wr = s["win"].mean() * 100
        avg = s["dev95_net030_pct"].mean()
        ex = s["ex_hs300"].mean()
        print(f"  {label:20s}: n={len(s):2d}, win={wr:5.1f}%, avg={avg:+6.2f}%, exHS300={ex:+6.2f}%, mult={mult:.3f}x")

    print("\n=== 5. EVERY 2026-10..12 >=5 BOARD EPISODE (BOUGHT & PENDING) ===")
    late = ep_df[ep_df["five_date"] >= "2026-09-25"][[
        "code", "name", "mkt", "five_date", "selected_height", "entry_date", "entry_gap_pct",
        "dev95_exit_date", "dev95_reason", "dev95_net030_pct", "day4_net030_pct",
        "cninfo_risk15d", "cninfo_sev15d", "news_reg15d", "zdjk_active"
    ]]
    print(late.to_string(index=False))


if __name__ == "__main__":
    main()
