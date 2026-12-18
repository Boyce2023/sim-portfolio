#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 1: Build 5Y strict-PIT governance narrative panel (10cm + 20cm, streak 1..3) with multi-horizon returns."""
from __future__ import annotations
import bisect, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
CACHE = HERE / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
from _gov_taxonomy import (
    load_broker_gov_events,
    load_flash_news_g1_events,
    load_kpl_governance_tags,
    load_notice_governance_events,
    load_top_youzi_lhb_map,
)

TRAD_PREFIXES = ("A", "B", "C13", "C14", "C15", "C17", "C18", "C19", "C20", "C21", "C22", "C25", "C26", "C29", "C30", "C31", "C32", "C33", "D", "E", "F", "G", "H", "K", "L", "N")


def round_px(x: float) -> float:
    return float(np.floor(x * 100.0 + 0.5) / 100.0)


def load_pit_fundamentals() -> dict[str, tuple[list[str], list[tuple[float, float]]]]:
    fn = pd.read_parquet(
        SIM / "data/a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "PARENT_NETPROFIT", "DEDUCT_BASIC_EPS", "WEIGHTAVG_ROE"],
    )
    fn["c6"] = fn["SECURITY_CODE"].astype(str).str[-6:].str.zfill(6)
    fn["ndt"] = pd.to_datetime(fn["NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    fn = fn[fn["ndt"].notna() & (fn["ndt"] >= "2019-01-01")].sort_values(["c6", "ndt"])
    out: dict[str, tuple[list[str], list[tuple[float, float]]]] = {}
    for c6, grp in fn.groupby("c6", sort=False):
        dts = grp["ndt"].tolist()
        is_loss = ((grp["PARENT_NETPROFIT"].fillna(0) < 0) | (grp["DEDUCT_BASIC_EPS"].fillna(0) < 0)).astype(float).tolist()
        roe = grp["WEIGHTAVG_ROE"].fillna(np.nan).astype(float).tolist()
        out[c6] = (dts, list(zip(is_loss, roe)))
    return out


def load_csrc_trad_map() -> dict[str, bool]:
    p = SIM / "data/csrc_industry_pit_clean.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype=str).fillna("")
    cc = "sec_code" if "sec_code" in df.columns else "code"
    df["c6"] = df[cc].astype(str).str[-6:].str.zfill(6)
    df = df.sort_values(["c6", "end_date"]).drop_duplicates("c6", keep="last")
    return {r.c6: str(r.industry).startswith(TRAD_PREFIXES) for r in df.itertuples(index=False)}


def find_event_in_window(ev_list: list[tuple] | None, dt: str, lookback_days: int) -> list[tuple]:
    if not ev_list:
        return []
    lo = (pd.Timestamp(dt) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    # Binary search
    dts = [x[0] for x in ev_list]
    i0 = bisect.bisect_left(dts, lo)
    i1 = bisect.bisect_right(dts, dt)
    return ev_list[i0:i1]


def main() -> None:
    t0 = time.time()
    print("[1/5] Loading stock_flow_chip_pit.parquet ...", flush=True)
    cols = [
        "date", "code6", "name", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
        "ret_20d", "ret_60d", "dd_from_20d_high",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
        "lhb_listed", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "fund_cnt", "top50_pm_cnt", "reg_risk_10d", "tox_90d",
    ]
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=cols)
    sfc["dt"] = pd.to_datetime(sfc["date"]).dt.strftime("%Y-%m-%d")
    sfc["c6"] = sfc["code6"].astype(str).str[-6:].str.zfill(6)
    sfc = sfc[sfc["board_type"].isin(["main", "gem", "star"]) | sfc["c6"].str.startswith(("000", "001", "002", "003", "600", "601", "603", "605", "300", "301", "688", "689"))].copy()
    sfc = sfc.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"]).reset_index(drop=True)
    sfc["adjf"] = np.where((sfc["close"] > 0) & sfc["adj_close"].notna() & (sfc["adj_close"] > 0), sfc["adj_close"] / sfc["close"], 1.0)
    sfc["is_20cm"] = sfc["c6"].str.startswith(("300", "301", "688", "689"))
    print(f"  loaded {len(sfc):,} rows ({sfc['dt'].min()}..{sfc['dt'].max()}) in {time.time()-t0:.1f}s", flush=True)

    # Latest clean name -> c6 map for flash_news matching
    nm_df = sfc.drop_duplicates("c6", keep="last")[["c6", "name"]]
    name_to_c6 = {str(r.name).strip(): r.c6 for r in nm_df.itertuples(index=False) if str(r.name).strip()}

    print("[2/5] Loading 4-source PIT governance events + LHB + fundamentals ...", flush=True)
    kpl_map = load_kpl_governance_tags()
    zt_c6s = set(sfc.loc[sfc["is_zt"].fillna(False).astype(bool), "c6"].unique())
    not_ev = load_notice_governance_events(zt_c6s)
    fl_ev = load_flash_news_g1_events(name_to_c6)
    br_ev = load_broker_gov_events()
    lhb_map = load_top_youzi_lhb_map()
    fund_map = load_pit_fundamentals()
    trad_map = load_csrc_trad_map()
    print(f"  kpl={len(kpl_map):,} notices_c6={len(not_ev):,} flash_c6={len(fl_ev):,} broker_c6={len(br_ev):,} lhb={len(lhb_map):,} in {time.time()-t0:.1f}s", flush=True)

    print("[3/5] Building per-stock arrays & extracting streak 1..3 non-ST events ...", flush=True)
    records = []
    for c6, grp in sfc.groupby("c6", sort=False):
        n = len(grp)
        if n < 5:
            continue
        dts = grp["dt"].to_numpy()
        o = grp["open"].to_numpy(float); h = grp["high"].to_numpy(float)
        l = grp["low"].to_numpy(float); c = grp["close"].to_numpy(float)
        af = grp["adjf"].to_numpy(float); ac = grp["adj_close"].to_numpy(float)
        is_zt = grp["is_zt"].fillna(False).to_numpy(bool)
        is_yz = grp["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = grp["is_dt"].fillna(False).to_numpy(bool)
        is_st = grp["is_st"].fillna(False).to_numpy(bool)
        stks = grp["streak"].fillna(0).to_numpy(int)
        ldays = grp["listed_days"].fillna(0).to_numpy(int)
        is20 = bool(grp["is_20cm"].iloc[0])
        lim = 1.20 if is20 else 1.10
        ma5 = pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float)

        # Indices of clean non-ST streak 1..3 ZT events with at least D2+D3 available
        idxs = np.where(is_zt & (~is_st) & (ldays >= 30) & (stks >= 1) & (stks <= 3))[0]
        if len(idxs) == 0:
            continue

        ne_c = not_ev.get(c6)
        fe_c = fl_ev.get(c6)
        be_c = br_ev.get(c6)
        f_tup = fund_map.get(c6)
        is_trad = trad_map.get(c6, False)

        for i in idxs:
            if i + 2 >= n:
                continue
            dt1 = str(dts[i])
            if dt1 < "2021-01-04":
                continue

            # 4-source strict PIT governance tags (<= dt1)
            kp = kpl_map.get((dt1, c6), {})
            g1_k, g2_k, g3_k = bool(kp.get("g1_kpl")), bool(kp.get("g2_kpl")), bool(kp.get("g3_kpl"))
            nhits = find_event_in_window(ne_c, dt1, 15)
            g1_n = any(x[1] == "G1" for x in nhits)
            g2_n = any(x[1] == "G2" for x in nhits)
            g3_n = any(x[1] == "G3" for x in nhits)
            fhits = find_event_in_window(fe_c, dt1, 10)
            g1_f = any(x[1] == "G1" for x in fhits)
            g2_f = any(x[1] == "G2" for x in fhits)
            g3_f = any(x[1] == "G3" for x in fhits)
            bhits = find_event_in_window(be_c, dt1, 20)
            b_pre = len(bhits) > 0
            # Post-5d broker research count (ONLY for post-hoc mechanism validation, NEVER as entry signal!)
            b_post5 = 0
            if be_c:
                dt_hi = (pd.Timestamp(dt1) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
                bdts = [x[0] for x in be_c]
                b_post5 = bisect.bisect_right(bdts, dt_hi) - bisect.bisect_right(bdts, dt1)

            g1 = g1_k or g1_n or g1_f
            g2 = g2_k or g2_n or g2_f
            g3 = g3_k or g3_n or g3_f or b_pre
            gov_any = g1 or g2 or g3
            src_cnt = int(g1_k or g2_k or g3_k) + int(g1_n or g2_n or g3_n) + int(g1_f or g2_f or g3_f) + int(b_pre)

            sample_txt = ""
            if fhits: sample_txt = f"[FL]{fhits[-1][2]}"
            elif nhits: sample_txt = f"[NT]{nhits[-1][2]}"
            elif kp.get("reason"): sample_txt = f"[KPL]{kp.get('reason')}"
            elif bhits: sample_txt = f"[BR]{bhits[-1][1]}"

            # PIT fundamentals (<= dt1)
            pit_loss, pit_roe = np.nan, np.nan
            if f_tup is not None:
                pos = bisect.bisect_right(f_tup[0], dt1) - 1
                if pos >= 0:
                    pit_loss, pit_roe = f_tup[1][pos]

            # LHB top youzi on D1
            lh = lhb_map.get((dt1, c6), {})

            # D2 execution physics (strictly adjf-aligned)
            j2 = i + 1
            dt2 = str(dts[j2])
            pre_d2 = c[i] * af[i] / af[j2]
            zt_d2 = round_px(pre_d2 * lim)
            d2_yizi_buy = bool(is_yz[j2] or o[j2] >= zt_d2 - 0.01)
            d2_o_pct = o[j2] / pre_d2 - 1.0
            d2_c_pct = c[j2] / pre_d2 - 1.0
            d2_h_pct = h[j2] / pre_d2 - 1.0
            d2_zt_flag = bool(is_zt[j2])

            # Physical continuation metrics (independent of entry rule, from D1 close!)
            ac1 = ac[i]
            ah_w3 = (h[i+1:min(n, i+4)] * af[i+1:min(n, i+4)]).max() / ac1 - 1.0
            ah_w5 = (h[i+1:min(n, i+6)] * af[i+1:min(n, i+6)]).max() / ac1 - 1.0
            ah_w10 = (h[i+1:min(n, i+11)] * af[i+1:min(n, i+11)]).max() / ac1 - 1.0
            zt_n5 = int(is_zt[i+1:min(n, i+6)].sum())
            zt_n10 = int(is_zt[i+1:min(n, i+11)].sum())

            def _sim_from(j_buy: int, buy_px: float) -> tuple[float, float, float, float, float, float, str, str]:
                af_b = af[j_buy]
                def _sell_o(js: int) -> tuple[float, str]:
                    k = js
                    while k < n:
                        pc = c[k-1] * af[k-1] / af[k]
                        dtp = round_px(pc * (0.80 if is20 else 0.90))
                        if h[k] <= dtp + 0.01 and c[k]/pc - 1.0 <= (-0.195 if is20 else -0.095):
                            k += 1; continue
                        return (o[k] * af[k] / af_b) / buy_px - 1.0, str(dts[k])
                    return (c[n-1] * af[n-1] / af_b) / buy_px - 1.0, str(dts[n-1])

                if j_buy + 1 >= n:
                    return (np.nan,)*6 + ("", "")
                r_t1o, dt_t1o = _sell_o(j_buy + 1)
                r_t1c = (c[j_buy+1] * af[j_buy+1] / af_b) / buy_px - 1.0
                r_t3c = (c[min(n-1, j_buy+3)] * af[min(n-1, j_buy+3)] / af_b) / buy_px - 1.0 if j_buy + 3 < n else np.nan
                r_t5c = (c[min(n-1, j_buy+5)] * af[min(n-1, j_buy+5)] / af_b) / buy_px - 1.0 if j_buy + 5 < n else np.nan

                # Ride exit: if buy day ZT -> ride while next open >= +0.5% and ZT; else T+1 open cut
                if not is_zt[j_buy]:
                    r_ride, dt_ride = r_t1o, dt_t1o
                else:
                    k = j_buy + 1
                    r_ride, dt_ride = r_t1o, dt_t1o
                    while k < n:
                        pc = c[k-1] * af[k-1] / af[k]
                        dtp = round_px(pc * (0.80 if is20 else 0.90))
                        if h[k] <= dtp + 0.01 and c[k]/pc - 1.0 <= (-0.195 if is20 else -0.095):
                            k += 1; continue
                        if o[k] / pc - 1.0 < 0.005:
                            r_ride = (o[k] * af[k] / af_b) / buy_px - 1.0; dt_ride = str(dts[k]); break
                        if is_zt[k] and k + 1 < n:
                            k += 1; continue
                        r_ride = (c[k] * af[k] / af_b) / buy_px - 1.0; dt_ride = str(dts[k]); break

                # MA5 trend exit (capture multi-day research fermentation!): starting j_buy+1, if close < MA5 -> sell next open, cap 15d
                r_ma5, dt_ma5 = r_t1o, dt_t1o
                k = j_buy + 1
                while k < min(n - 1, j_buy + 15):
                    if np.isfinite(ma5[k]) and ac[k] < ma5[k]:
                        r_ma5, dt_ma5 = _sell_o(k + 1)
                        break
                    k += 1
                else:
                    r_ma5, dt_ma5 = _sell_o(min(n - 1, j_buy + 15))
                return r_t1o, r_t1c, r_t3c, r_t5c, r_ride, r_ma5, dt_ride, dt_ma5

            # 1) D2_OPEN entry
            if not d2_yizi_buy and o[j2] > 0:
                ro_t1o, ro_t1c, ro_t3c, ro_t5c, ro_ride, ro_ma5, dt_o_ride, dt_o_ma5 = _sim_from(j2, o[j2])
            else:
                ro_t1o = ro_t1c = ro_t3c = ro_t5c = ro_ride = ro_ma5 = np.nan
                dt_o_ride = dt_o_ma5 = ""

            # 2) D2_BREAKOUT entry (10cm: max(o*1.012, pre*1.065); 20cm: max(o*1.02, pre*1.12))
            bo_trig = min(zt_d2, max(round_px(o[j2] * (1.02 if is20 else 1.012)), round_px(pre_d2 * (1.12 if is20 else 1.065))))
            bo_hit = (not d2_yizi_buy) and (o[j2] < bo_trig) and (h[j2] >= bo_trig - 1e-6)
            if bo_hit:
                rb_t1o, _, _, rb_t5c, rb_ride, rb_ma5, dt_b_ride, dt_b_ma5 = _sim_from(j2, bo_trig)
            else:
                rb_t1o = rb_t5c = rb_ride = rb_ma5 = np.nan; dt_b_ride = dt_b_ma5 = ""

            # 3) D3_FANBAO entry (if D2 broke & not DT, D3 intraday breakout +5% / +10%)
            fb_hit = False
            rf_t1o = rf_ride = rf_ma5 = np.nan; dt3 = ""; dt_f_ride = ""
            if (not d2_zt_flag) and (not is_dt[j2]) and (j2 + 2 < n):
                j3 = j2 + 1; dt3 = str(dts[j3])
                pre_d3 = c[j2] * af[j2] / af[j3]
                zt_d3 = round_px(pre_d3 * lim)
                fb_trig = min(zt_d3, round_px(pre_d3 * (1.10 if is20 else 1.05)))
                if (not is_yz[j3]) and o[j3] < fb_trig and h[j3] >= fb_trig - 1e-6:
                    fb_hit = True
                    rf_t1o, _, _, _, rf_ride, rf_ma5, dt_f_ride, _ = _sim_from(j3, fb_trig)

            row_i = grp.iloc[i]
            records.append({
                "dt1": dt1, "dt2": dt2, "dt3": dt3, "c6": c6, "name": str(row_i["name"]),
                "is_20cm": is20, "streak": int(stks[i]), "is_yizi_d1": bool(is_yz[i]),
                "amt_yi": float(row_i["amt_yi"] or 0.0), "float_mv_yi": float(row_i["float_mv_yi"] or 0.0),
                "real_free_mcap_yi": float(row_i["real_free_mcap_yi"] or 0.0),
                "turn_pct": float(row_i["turn_pct"] or 0.0),
                "ret_20d": float(row_i["ret_20d"] or 0.0), "ret_60d": float(row_i["ret_60d"] or 0.0),
                "dd20": float(row_i["dd_from_20d_high"] or 0.0), "zt_cnt_20d": int(row_i["zt_cnt_20d"] or 0),
                "g1_op": g1, "g2_ctrl": g2, "g3_restr": g3, "gov_any": gov_any, "gov_src_cnt": src_cnt,
                "g1_kpl": g1_k, "g2_kpl": g2_k, "g3_kpl": g3_k,
                "g1_not": g1_n, "g2_not": g2_n, "g3_not": g3_n,
                "g1_fl": g1_f, "g2_fl": g2_f, "b_pre": b_pre, "b_post5": b_post5,
                "kpl_plate": str(kp.get("plate") or ""), "gov_plate_sz": int(kp.get("gov_plate_sz") or 0),
                "sample_txt": sample_txt,
                "pit_loss": pit_loss, "pit_roe": pit_roe, "is_trad": is_trad,
                "lhb_listed": bool(row_i["lhb_listed"]),
                "lhb_inst_1d_yi": float(row_i["lhb_inst_net_1d_yi"] or 0.0),
                "lhb_youzi_yi": float(row_i["lhb_youzi_net_yi"] or 0.0),
                "lhb_north_yi": float(row_i["lhb_north_net_yi"] or 0.0),
                "lhb_lasa_pct": float(row_i["lhb_lasa_buy_pct"] or 0.0),
                "top_yz_buy_yi": float(lh.get("top_yz_buy_yi", 0.0)),
                "top_yz_cnt": int(lh.get("top_yz_cnt", 0)),
                "top_yz_names": str(lh.get("top_yz_names", "")),
                "north_buy_yi": float(lh.get("north_buy_yi", 0.0)),
                "inst_buy_yi": float(lh.get("inst_buy_yi", 0.0)),
                "fund_cnt": int(row_i["fund_cnt"] or 0), "top50_pm_cnt": int(row_i["top50_pm_cnt"] or 0),
                "reg_risk_10d": bool(row_i["reg_risk_10d"]), "tox_90d": bool(row_i["tox_90d"]),
                "d2_yizi_buy": d2_yizi_buy, "d2_o_pct": d2_o_pct, "d2_c_pct": d2_c_pct, "d2_h_pct": d2_h_pct,
                "d2_is_zt": d2_zt_flag,
                "max_hi_3d": ah_w3, "max_hi_5d": ah_w5, "max_hi_10d": ah_w10,
                "zt_next5d": zt_n5, "zt_next10d": zt_n10,
                "ro_t1o": ro_t1o, "ro_t1c": ro_t1c, "ro_t3c": ro_t3c, "ro_t5c": ro_t5c,
                "ro_ride": ro_ride, "ro_ma5": ro_ma5, "dt_o_ride": dt_o_ride, "dt_o_ma5": dt_o_ma5,
                "bo_hit": bo_hit, "rb_t1o": rb_t1o, "rb_t5c": rb_t5c, "rb_ride": rb_ride, "rb_ma5": rb_ma5,
                "dt_b_ride": dt_b_ride, "dt_b_ma5": dt_b_ma5,
                "fb_hit": fb_hit, "rf_t1o": rf_t1o, "rf_ride": rf_ride, "rf_ma5": rf_ma5, "dt_f_ride": dt_f_ride,
            })

    out_df = pd.DataFrame(records)
    # Add daily governance count across market (diffusion proxy)
    gov_daily_cnt = out_df[out_df["gov_any"] & (out_df["streak"] == 1)].groupby("dt1").size().to_dict()
    out_df["mkt_gov_1b_cnt"] = out_df["dt1"].map(gov_daily_cnt).fillna(0).astype(int)

    out_p = CACHE / "gov_panel_5y.parquet"
    out_df.to_parquet(out_p, index=False)
    print(f"[DONE] Saved {len(out_df):,} rows to {out_p} in {time.time()-t0:.1f}s")
    s1 = out_df[out_df["streak"] == 1]
    print(f"  1B total={len(s1):,} (10cm={(~s1['is_20cm']).sum():,}, 20cm={s1['is_20cm'].sum():,})")
    print(f"  1B gov_any={s1['gov_any'].sum():,} | G1_op={s1['g1_op'].sum():,} | G2_ctrl={s1['g2_ctrl'].sum():,} | G3_restr={s1['g3_restr'].sum():,} | multi_src={(s1['gov_src_cnt']>=2).sum():,}")
    # Sanity check: Yonghui 2024 captured?
    yh_chk = s1[(s1["c6"] == "601933") & (s1["dt1"].str.startswith("2024"))]
    print(f"  Sanity check Yonghui 2024 1B rows={len(yh_chk)}:")
    if not yh_chk.empty:
        print(yh_chk[["dt1", "gov_any", "g1_op", "g2_ctrl", "g3_restr", "amt_yi", "float_mv_yi", "top_yz_buy_yi", "sample_txt"]].to_string(index=False))


if __name__ == "__main__":
    main()
