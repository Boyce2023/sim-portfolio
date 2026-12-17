#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 3: Table 3 (Intraday 10:30 / 13:45(1m) / 14:30 / 14:55 sell slippage) & 2026-12-17 002472 case study."""
from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w1_sell_3s_orderbook"


def round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def safe_cage_floor(bench: float, dt_px: float) -> float:
    if bench <= 0.0:
        return round2(dt_px)
    px = round2(min(bench * 0.982, bench - 0.08))
    return max(0.01, max(round2(dt_px), px))


def hard_cage_floor(bench: float, dt_px: float) -> float:
    if bench <= 0.0:
        return round2(dt_px)
    return max(0.01, max(round2(dt_px), round2(bench * 0.98)))


def to_tsec(hh: int) -> int:
    return (hh // 10000) * 3600 + ((hh // 100) % 100) * 60 + (hh % 100)


def is_sealed_dt_row(last_px: float, open_px: float, ask1: float, bidv1: float, dt_px: float) -> bool:
    if dt_px <= 0.0:
        return False
    ref = last_px if last_px > 0.0 else open_px
    return (ref > 0.0) and (ref <= dt_px + 0.005) and (ask1 > 0.0) and (ask1 <= dt_px + 0.005) and (bidv1 <= 0.0)


def is_sealed_zt_row(last_px: float, open_px: float, bid1: float, askv1: float, zt_px: float) -> bool:
    if zt_px <= 0.0:
        return False
    ref = last_px if last_px > 0.0 else open_px
    return (ref >= zt_px - 0.005) and (bid1 >= zt_px - 0.005) and (askv1 <= 0.0)


def calc_vwap_row(amt: float, vol: float, last_px: float, pre_close: float, lim_pct: float) -> float:
    if amt <= 0.0 or vol <= 0.0 or last_px <= 0.0:
        return 0.0
    v1 = amt / vol
    v2 = amt / (vol * 100.0)
    cand = v2 if abs(v2 / last_px - 1.0) < abs(v1 / last_px - 1.0) else v1
    if pre_close > 0.0:
        lo = pre_close * (1.0 - lim_pct) * 0.99
        hi = pre_close * (1.0 + lim_pct) * 1.01
        if not (lo <= cand <= hi) or not (0.65 * last_px <= cand <= 1.35 * last_px):
            return 0.0
    return cand


def build_intraday_windows(df3: pd.DataFrame, meta_df: pd.DataFrame) -> dict[str, list[dict]]:
    windows = {"1030": (103000, 103505), "1430": (143000, 144000), "1455": (145500, 150005)}
    keys = set(zip(meta_df["c6"], meta_df["trade_date"]))
    meta_map = meta_df.set_index(["c6", "trade_date"]).to_dict("index")

    hh_all = df3["hhmmss_ms"].str[:6].astype(int)
    df3_sub = df3[(hh_all >= 102950) & (hh_all <= 150005)].copy()
    df3_sub["hh"] = hh_all.loc[df3_sub.index]
    df3_sub = df3_sub[df3_sub.set_index(["c6", "trade_date"]).index.isin(keys)].sort_values(["c6", "trade_date", "hhmmss_ms"])

    out: dict[str, list[dict]] = {w: [] for w in windows}
    for (c6, dt), g in df3_sub.groupby(["c6", "trade_date"], sort=False):
        m = meta_map[(c6, dt)]
        pre_close = float(m["pre_close"])
        dt_px = float(m["dt_px"])
        zt_px = float(m["zt_px"])
        lim_pct = float(m["lim_pct"])
        open_px = float(m["open"]) if pd.notna(m["open"]) else float(g["open"].iloc[0])
        hh = g["hh"].values

        for wname, (t_start, t_end) in windows.items():
            mask = (hh >= t_start) & (hh <= t_end)
            gw = g[mask]
            if len(gw) < 3:
                continue
            lp0 = float(gw["last"].iloc[0])
            b10 = float(gw["bid1"].iloc[0])
            a10 = float(gw["ask1"].iloc[0])
            bv10 = float(gw["bidv1"].iloc[0])
            av10 = float(gw["askv1"].iloc[0])
            if lp0 <= 0.0:
                continue
            # Exclude sealed ZT or sealed DT at trigger moment (would not fire normal sell)
            if is_sealed_zt_row(lp0, open_px, b10, av10, zt_px):
                continue
            if is_sealed_dt_row(lp0, open_px, a10, bv10, dt_px):
                continue

            vwap0 = calc_vwap_row(float(gw["amount"].iloc[0]), float(gw["volume"].iloc[0]), lp0, pre_close, lim_pct)
            h0 = float(gw["high"].iloc[0])
            is_vwap_cut = (vwap0 > 0.0) and (lp0 < vwap0 - 1e-6)
            is_zhaban = (h0 >= zt_px - 0.005) and (not is_sealed_zt_row(lp0, open_px, b10, av10, zt_px))

            hhw = gw["hh"].values
            sec_arr = np.array([to_tsec(int(x)) for x in hhw], dtype=np.int32)
            bid_px = np.column_stack([gw[f"bid{k}"].values for k in range(1, 6)]).astype(np.float64)
            bid_vol = np.column_stack([gw[f"bidv{k}"].values for k in range(1, 6)]).astype(np.float64)

            out[wname].append({
                "c6": c6,
                "trade_date": dt,
                "is_star": c6.startswith(("688", "689")),
                "dt_px": dt_px,
                "zt_px": zt_px,
                "open": open_px,
                "trig_last": lp0,
                "trig_bid1": b10 if b10 > 0 else lp0,
                "is_vwap_cut": bool(is_vwap_cut),
                "is_zhaban": bool(is_zhaban),
                "hh": hhw.astype(np.int32),
                "sec": sec_arr,
                "last": gw["last"].values.astype(np.float64),
                "ask1": gw["ask1"].values.astype(np.float64),
                "vol": gw["volume"].values.astype(np.float64),
                "bid_px": bid_px,
                "bid_vol": bid_vol,
                "end_close_px": float(gw["last"].iloc[-1]) if float(gw["last"].iloc[-1]) > 0 else lp0,
            })
    return out


def pick_bench(tk: dict, i: int) -> float:
    b1 = tk["bid_px"][i, 0]
    if b1 > 0:
        return b1
    a1 = tk["ask1"][i]
    if a1 > 0:
        return a1
    return tk["last"][i] if tk["last"][i] > 0 else tk["open"]


def pick_level_px(tk: dict, i: int, level: str) -> float:
    dt_px = tk["dt_px"]
    zt_px = tk["zt_px"]
    bench = pick_bench(tk, i)
    c_floor = hard_cage_floor(bench, dt_px)
    if level == "bid1":
        raw = tk["bid_px"][i, 0] if tk["bid_px"][i, 0] > 0 else bench
    elif level == "bid2":
        raw = tk["bid_px"][i, 1] if tk["bid_px"][i, 1] > 0 else (tk["bid_px"][i, 0] if tk["bid_px"][i, 0] > 0 else bench)
    elif level == "bid3":
        raw = tk["bid_px"][i, 2] if tk["bid_px"][i, 2] > 0 else (tk["bid_px"][i, 1] if tk["bid_px"][i, 1] > 0 else bench)
    elif level == "bid5":
        bvs = [tk["bid_px"][i, k] for k in range(4, -1, -1) if tk["bid_px"][i, k] > 0]
        raw = bvs[0] if bvs else bench
    elif level == "cage_floor":
        raw = safe_cage_floor(bench, dt_px)
    else:
        raw = bench
    px = round2(raw)
    if zt_px > 0:
        px = min(px, round2(zt_px))
    return max(c_floor, px)


def sim_intraday_one(tk: dict, notional: float, init_level: str, chase_step_sec: int, is_1455: bool) -> dict:
    trig_last = tk["trig_last"]
    trig_bid1 = tk["trig_bid1"]
    dt_px = tk["dt_px"]
    raw_shares = int(notional / trig_last)
    q_target = max(200, (raw_shares // 100) * 100) if tk["is_star"] else max(100, (raw_shares // 100) * 100)
    rem = q_target
    filled_shares = 0
    filled_amt = 0.0

    ladders = {
        "cage_floor": ["cage_floor"],
        "bid1": ["bid1", "bid2", "bid5", "cage_floor"],
        "bid2": ["bid2", "bid5", "cage_floor"],
        "bid3": ["bid3", "cage_floor"],
    }
    ladder = ladders[init_level]
    rung_idx = 0

    sec_arr = tk["sec"]
    hh_arr = tk["hh"]
    t0 = int(sec_arr[0])
    active = False
    is_resting = False
    lim_px = 0.0
    order_submit_sec = -1
    unfreeze_until_sec = t0
    rehang_count = 0
    last_fill_sec = -1
    closing_unfreeze_done = False

    for i in range(len(sec_arr)):
        t = int(sec_arr[i])
        hh = int(hh_arr[i])
        dt_locked = is_sealed_dt_row(tk["last"][i], tk["open"], tk["ask1"][i], tk["bid_vol"][i, 0], dt_px)

        # Enforce 14:57 closing auction no-cancel rule (per 04_sell_guard.py: unfreeze at 14:56:42..14:56:50, sell at dt_px at >=14:57:00)
        if is_1455 and hh >= 145642 and hh < 145700 and active and rem > 0 and not closing_unfreeze_done and not dt_locked:
            active = False
            is_resting = False
            unfreeze_until_sec = to_tsec(145700)
            closing_unfreeze_done = True
            rehang_count += 1
            continue
        if is_1455 and hh >= 145700:
            if not dt_locked and rem > 0:
                # 14:57 closing auction matches at 15:00 close price (if >= dt_px)
                c_px = tk["end_close_px"]
                if c_px >= dt_px - 1e-6:
                    filled_shares += rem
                    filled_amt += rem * c_px
                    rem = 0
                    last_fill_sec = int(sec_arr[-1])
            break

        if active and rem > 0 and chase_step_sec > 0 and (t - order_submit_sec >= chase_step_sec) and (not dt_locked):
            if not (is_1455 and hh >= 145650):
                active = False
                is_resting = False
                unfreeze_until_sec = t + 3
                rehang_count += 1
                rung_idx = min(rung_idx + 1, len(ladder) - 1)
                continue

        if not active and rem > 0 and t >= unfreeze_until_sec and not dt_locked:
            lim_px = pick_level_px(tk, i, ladder[rung_idx])
            active = True
            is_resting = False
            order_submit_sec = t

        if not active or rem <= 0 or dt_locked:
            continue

        bid1 = tk["bid_px"][i, 0]
        if bid1 >= lim_px and bid1 > 0:
            if not is_resting:
                for k in range(5):
                    bk = tk["bid_px"][i, k]
                    vk_shares = int(tk["bid_vol"][i, k]) * 100
                    if bk >= lim_px and bk > 0 and vk_shares > 0 and rem > 0:
                        take = min(rem, vk_shares)
                        filled_shares += take
                        filled_amt += take * bk
                        rem -= take
                        last_fill_sec = t
                if rem > 0:
                    is_resting = True
            else:
                avail = sum(
                    int(tk["bid_vol"][i, k]) * 100
                    for k in range(5)
                    if tk["bid_px"][i, k] >= lim_px and tk["bid_px"][i, k] > 0
                )
                take = min(rem, avail) if avail > 0 else 0
                if take > 0:
                    filled_shares += take
                    filled_amt += take * lim_px
                    rem -= take
                    last_fill_sec = t
        elif is_resting and i > 0:
            dvol = tk["vol"][i] - tk["vol"][i - 1]
            lp = tk["last"][i]
            a1 = tk["ask1"][i]
            if dvol > 0 and ((lp > lim_px + 1e-6) or (abs(lp - lim_px) < 1e-6 and a1 > lim_px + 1e-6)):
                filled_shares += rem
                filled_amt += rem * lim_px
                rem = 0
                last_fill_sec = t
        else:
            is_resting = True

        if rem <= 0:
            break

    final_ok = (rem == 0)
    one_shot_ok = final_ok and (rehang_count == 0)
    avg_px = (filled_amt / filled_shares) if filled_shares > 0 else np.nan
    slip_vs_last = ((avg_px / trig_last) - 1.0) * 1e4 if np.isfinite(avg_px) else np.nan
    slip_vs_bid1 = ((avg_px / trig_bid1) - 1.0) * 1e4 if np.isfinite(avg_px) else np.nan
    return {
        "one_shot_ok": one_shot_ok,
        "final_ok": final_ok,
        "slip_vs_last_bps": slip_vs_last,
        "slip_vs_bid1_bps": slip_vs_bid1,
        "fill_sec": float(last_fill_sec - t0) if final_ok else np.nan,
    }


def analyze_1345_from_1m(lb_meta: pd.DataFrame) -> pd.DataFrame:
    m1 = pd.read_parquet(
        SIM / "data/qmt_daily_1m_archive.parquet",
        columns=["c6", "trade_date", "hhmm", "open", "high", "low", "close"],
    )
    m1["hhmm_str"] = m1["hhmm"].astype(str).str.zfill(4)
    keys = set(zip(lb_meta["c6"], lb_meta["trade_date"]))
    sub = m1[m1["hhmm_str"].isin(["1344", "1345", "1346", "1347", "1348", "1350"])].copy()
    sub = sub[sub.set_index(["c6", "trade_date"]).index.isin(keys)].copy()
    piv = sub.pivot_table(index=["c6", "trade_date"], columns="hhmm_str", values="close", aggfunc="first")
    m = lb_meta.merge(piv, on=["c6", "trade_date"], how="inner")
    m = m[(~m["is_open_zt"]) & m["1345"].notna() & m["1346"].notna()].copy()
    # Filter to not already sealed ZT at 13:45
    m = m[m["1345"] < m["zt_px"] - 0.005].copy()
    rows = []
    for grp_name, g in [("LayerB_1345_All_NonZT", m)] + [(k, v) for k, v in m.groupby("strat_group")]:
        c45 = g["1345"]
        for tgt in ["1346", "1347", "1350"]:
            if tgt not in g:
                continue
            diff_bps = (g[tgt] / c45 - 1.0) * 1e4
            rows.append({
                "group": grp_name,
                "n_stocks": int(len(g)),
                "horizon": f"1345_to_{tgt}",
                "mean_bps": round(float(diff_bps.mean()), 2),
                "med_bps": round(float(diff_bps.median()), 2),
                "p5_bps": round(float(diff_bps.quantile(0.05)), 2),
            })
    return pd.DataFrame(rows)


def run_002472_case_study() -> None:
    all_items = []
    for p in range(4):
        url = f"https://stock.gtimg.cn/data/index.php?appn=detail&action=data&c=sz002472&p={p}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as r:
            txt = r.read().decode("gbk", "replace")
        if '"' in txt:
            body = txt.split('"')[1]
            all_items.extend([x for x in body.split("|") if x.strip()])

    rows = []
    for it in all_items:
        parts = it.split("/")
        if len(parts) >= 7:
            tstr = parts[1]
            px = float(parts[2])
            chg = float(parts[3])
            vol_lots = int(parts[4])
            amt = float(parts[5])
            side = parts[6]
            avg_tick_px = amt / (vol_lots * 100.0) if vol_lots > 0 else px
            rows.append({
                "time": tstr,
                "last": px,
                "tick_vwap": round(avg_tick_px, 4),
                "chg": chg,
                "vol_lots": vol_lots,
                "amt_wan": round(amt / 1e4, 2),
                "side": side,
                "bps_vs_open": round((px / 49.60 - 1.0) * 1e4, 2),
            })
    df_002472 = pd.DataFrame(rows)
    df_002472.to_csv(OUT / "case_002472_20261217_3s.csv", index=False)

    # Counterfactual fills for 4,500 shares (~22.3w)
    cf = [
        {"method": "Actual_QMT_092858_Prebury_49.00 (-1.21%)", "exec_time": "09:30:01", "avg_px": 49.1222, "slip_vs_open_bps": round((49.1222/49.60 - 1)*1e4, 2), "proceeds": 221050.0, "diff_vs_actual": 0.0},
    ]
    for ts in ["09:30:00", "09:30:03", "09:30:06", "09:30:09", "09:30:12", "09:30:15", "09:30:30", "09:31:00"]:
        sub = df_002472[df_002472["time"] == ts]
        if len(sub):
            px = float(sub["last"].iloc[0])
            proc = round(px * 4500.0, 2)
            cf.append({
                "method": f"Delayed_Snapshot_Last@{ts}",
                "exec_time": ts,
                "avg_px": px,
                "slip_vs_open_bps": round((px / 49.60 - 1.0) * 1e4, 2),
                "proceeds": proc,
                "diff_vs_actual": round(proc - 221050.0, 2),
            })
    pd.DataFrame(cf).to_csv(OUT / "case_002472_counterfactual.csv", index=False)


def main() -> None:
    cols3 = ["c6", "trade_date", "hhmmss_ms", "last", "open", "high", "volume", "amount",
             "bid1", "bid2", "bid3", "bid4", "bid5", "ask1", "bidv1", "bidv2", "bidv3", "bidv4", "bidv5", "askv1"]
    df3 = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet", columns=cols3)
    lb_meta = pd.read_parquet(OUT / "layer_b_candidate_meta.parquet")

    win_dict = build_intraday_windows(df3, lb_meta)

    configs = [
        ("cage_floor", 0),
        ("bid1_chase3s", 3),
        ("bid1_chase6s", 6),
        ("bid2_chase3s", 3),
        ("bid2_chase6s", 6),
        ("bid3_chase3s", 3),
        ("bid3_chase6s", 6),
    ]

    t3_rows = []
    for wname, pool_list in [
        ("1030_All_NonZT", win_dict["1030"]),
        ("1030_VWAP_Triggered", [x for x in win_dict["1030"] if x["is_vwap_cut"]]),
        ("1430_All_NonZT", win_dict["1430"]),
        ("1430_Zhaban_Triggered", [x for x in win_dict["1430"] if x["is_zhaban"]]),
        ("1455_All_NonZT", win_dict["1455"]),
    ]:
        is_1455 = wname.startswith("1455")
        for notional, n_tag in [(250_000.0, "25w"), (500_000.0, "50w"), (1_000_000.0, "100w")]:
            if n_tag != "25w" and ("All_NonZT" in wname and wname != "1030_All_NonZT"):
                # Run sensitivity on all trigger-filtered + 1030_All + 1455_All
                pass
            cage_avg = None
            for cname, ch in configs:
                lvl = cname.split("_")[0] if cname != "cage_floor" else "cage_floor"
                res = [sim_intraday_one(tk, notional, lvl, ch, is_1455) for tk in pool_list]
                df_r = pd.DataFrame(res)
                s_last = df_r["slip_vs_last_bps"].dropna()
                s_bid1 = df_r["slip_vs_bid1_bps"].dropna()
                fin = df_r[df_r["final_ok"]]
                avg_last = float(s_last.mean()) if len(s_last) else np.nan
                if cname == "cage_floor":
                    cage_avg = avg_last
                t3_rows.append({
                    "window": wname,
                    "notional": n_tag,
                    "strategy": cname,
                    "n_stocks": int(len(pool_list)),
                    "one_shot_fill_pct": round(float(df_r["one_shot_ok"].mean() * 100.0), 2),
                    "final_fill_pct": round(float(df_r["final_ok"].mean() * 100.0), 2),
                    "avg_slip_vs_last_bps": round(avg_last, 2),
                    "avg_slip_vs_bid1_bps": round(float(s_bid1.mean()), 2) if len(s_bid1) else np.nan,
                    "saved_vs_cage_bps": round(avg_last - cage_avg, 2) if (cage_avg is not None and np.isfinite(avg_last)) else 0.0,
                    "med_slip_vs_last_bps": round(float(s_last.median()), 2) if len(s_last) else np.nan,
                    "p5_slip_vs_last_bps": round(float(s_last.quantile(0.05)), 2) if len(s_last) else np.nan,
                    "avg_fill_sec": round(float(fin["fill_sec"].mean()), 2) if len(fin) else np.nan,
                })
    pd.DataFrame(t3_rows).to_csv(OUT / "table3_intraday_3s_summary.csv", index=False)

    df_1345 = analyze_1345_from_1m(lb_meta)
    df_1345.to_csv(OUT / "table3_1345_1m_supplement.csv", index=False)

    run_002472_case_study()
    print("Step 3 done! Intraday windows:", {k: len(v) for k, v in win_dict.items()})


if __name__ == "__main__":
    main()
