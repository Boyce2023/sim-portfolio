#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Part 1: Complete 19-Stock Micro-DNA & Buyability Reconstruction (RD058 Stage 1)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage1_19monster_dna"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verified (code6, ign_date, peak_date, wave2_sig_date_or_none, archetype)
# Every date below was verified directly on daily adj_close/open/high/low/volume tables.
SPECS_19: dict[str, tuple[str, str, str | None, str]] = {
    "600776": ("2018-11-26", "2019-03-07", "2019-02-11", "(A) 换手连板情绪总龙"),
    "002291": ("2019-12-13", "2020-01-20", "2020-01-09", "(A) 换手连板情绪总龙"),
    "300677": ("2020-01-07", "2021-01-25", "2020-04-09", "(C) 景气/涨价/小盘真空趋势大妖"),
    "300313": ("2020-08-19", "2020-09-08", "2020-09-02", "(A) 换手连板情绪总龙"),
    "600121": ("2020-11-20", "2020-12-31", "2020-12-18", "(A) 换手连板情绪总龙"),
    "002432": ("2021-11-15", "2022-04-14", "2021-12-13", "(C) 景气/涨价/小盘真空趋势大妖"),
    "003039": ("2021-03-08", "2021-05-31", "2021-05-26", "(B) 一字/压异动超级二波"),
    "000957": ("2022-05-13", "2022-07-18", "2022-06-17", "(B) 一字/压异动超级二波"),
    "002761": ("2022-02-07", "2022-05-10", "2022-04-26", "(A) 换手连板情绪总龙"),
    "000721": ("2022-10-19", "2022-12-28", "2022-12-12", "(A) 换手连板情绪总龙"),
    "603178": ("2023-09-28", "2023-12-26", "2023-11-17", "(A) 换手连板情绪总龙"),
    "002855": ("2023-08-30", "2023-10-09", "2023-09-20", "(B) 一字/压异动超级二波"),
    "301205": ("2023-02-07", "2023-07-03", "2023-03-29", "(C) 景气/涨价/小盘真空趋势大妖"),
    "300641": ("2024-04-09", "2024-06-12", "2024-04-29", "(C) 景气/涨价/小盘真空趋势大妖"),
    "830799": ("2024-09-27", "2024-10-21", "2024-10-14", "(D) 北交所弹性妖"),
    "603366": ("2024-11-04", "2024-11-29", "2024-11-12", "(A) 换手连板情绪总龙"),
    "002931": ("2025-12-17", "2026-02-05", None, "(B) 一字/压异动超级二波"),
    "000592": ("2025-10-17", "2025-12-30", "2025-11-28", "(B) 一字/压异动超级二波"),
    "605255": ("2025-08-22", "2025-12-30", "2025-10-22", "(B) 一字/压异动超级二波"),
}


def _limit_thr(code6: str, ds: str) -> float:
    if code6.startswith(("83", "87", "43", "92")):
        return 0.295
    if code6.startswith(("300", "301", "688", "689")):
        return 0.195 if ds >= "2020-08-24" else 0.095
    return 0.095


def _load_stock_series(code6: str, alt_codes: list[str], ad_sub: pd.DataFrame, sfc_sub: pd.DataFrame) -> pd.DataFrame:
    if code6 == "830799":
        df = sfc_sub[sfc_sub["code6"].isin(alt_codes)].sort_values("ds").reset_index(drop=True)
        df["adj_open"] = df["open"] * (df["adj_close"] / df["close"].replace(0, np.nan))
        df["op_ret"] = df["open_ret"]
        df["zt_flag"] = df["is_zt"].fillna(False).astype(bool)
        df["yizi_flag"] = df["is_yizi"].fillna(False).astype(bool)
        df["halt_flag"] = (df["open"] <= 0) | df["close"].isna()
        return df

    df = ad_sub[ad_sub["c6"] == code6].sort_values("ds").reset_index(drop=True)
    df["pre_ac"] = df["adj_close"].shift(1)
    df["ret"] = df["adj_close"] / df["pre_ac"] - 1.0
    ratio = df["adj_close"] / df["close"].replace(0, np.nan)
    df["adj_open"] = df["open"] * ratio
    df["op_ret"] = df["adj_open"] / df["pre_ac"] - 1.0
    thrs = np.array([_limit_thr(code6, d) for d in df["ds"]], dtype=float)
    df["thr"] = thrs
    df["zt_flag"] = (df["ret"] >= thrs) & (df["close"] >= df["high"] - 1e-4)
    df["yizi_flag"] = df["zt_flag"] & (df["low"] >= df["high"] - 1e-4) & (df["open"] >= df["high"] - 1e-4)
    df["halt_flag"] = (df["open"] <= 0) | (df["volume"] <= 0)
    df["amt_yi"] = df["amount"] / 1e8
    df["float_mv_yi_ad"] = df["close"] * df["oshare"] / 1e8

    # Merge SFC PIT columns for 2021+ (keep OHLC-derived zt/yizi flags so IPO first-5d yizis like 003039 are preserved)
    sf = sfc_sub[sfc_sub["code6"].isin(alt_codes)].drop_duplicates("ds")
    if not sf.empty:
        keep_cols = [c for c in sf.columns if c not in df.columns or c == "ds"]
        df = df.merge(sf[keep_cols], on="ds", how="left")
        if "is_zt" in df.columns:
            m_sf = df["is_zt"].notna() & (df["listed_days"].fillna(999) > 5)
            df.loc[m_sf, "zt_flag"] = df.loc[m_sf, "zt_flag"] | df.loc[m_sf, "is_zt"].astype(bool)
            df.loc[m_sf, "yizi_flag"] = df.loc[m_sf, "yizi_flag"] | df.loc[m_sf, "is_yizi"].astype(bool)
            df.loc[df["open_ret"].notna(), "op_ret"] = df.loc[df["open_ret"].notna(), "open_ret"].astype(float)
    return df


def main() -> None:
    roster = json.load(open(DATA_DIR / "monster_stocks_2019_2025_buwen_roster.json"))["stocks"]
    all_codes = [c for s in roster for c in s["alt_codes"]]

    ad = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_daily.parquet")
    ad["c6"] = ad["ticker"].astype(str).str[:6]
    ad = ad[ad["c6"].isin(all_codes)].copy()
    ad["ds"] = ad["date"].astype(str).str[:10]

    sfc = pd.read_parquet(DATA_DIR / "feature_store/stock_flow_chip_pit.parquet", filters=[("code6", "in", all_codes)])
    sfc["ds"] = sfc["date"].astype(str).str[:10]

    # Pre-2021 PIT fund / top50pm / margin tables (and full-period fallback)
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet")
    fh["c6"] = fh["code"].astype(str).str.zfill(6)
    fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]

    pm = pd.read_parquet(DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet")
    pm["c6"] = pm["stock_code"].astype(str).str.zfill(6)
    pm["avail"] = pm["pit_avail_date"].astype(str).str[:10]

    mg = pd.read_parquet(DATA_DIR / "a_margin_pit_2015_2026.parquet", filters=[("code", "in", all_codes)])
    mg["c6"] = mg["code"].astype(str).str.zfill(6)
    mg["avail"] = mg["pit_avail_date"].astype(str).str[:10]

    rt5 = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet")
    rt5["ds"] = rt5["pub_datetime_cst"].astype(str).str[:10]
    rt16 = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_2016_2020.parquet")
    rt16["ds"] = rt16["pub_datetime_cst"].astype(str).str[:10]
    rt_all = pd.concat([rt16, rt5], ignore_index=True)

    con_cn = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)

    rows_out: list[dict[str, Any]] = []
    for s in roster:
        c = s["code6"]
        alts = s["alt_codes"]
        ign_d, peak_d, w2_sig_d, arch = SPECS_19[c]
        df = _load_stock_series(c, alts, ad, sfc)

        ig_i = int(df.index[df["ds"] == ign_d][0])
        pk_i = int(df.index[df["ds"] == peak_d][0])

        # Base low within 150 trading days prior to ign_date (for IPO 003039 -> listing day)
        lo_bound = max(0, ig_i - 150)
        pre_win = df.loc[lo_bound:ig_i]
        lw_i = int(pre_win["adj_close"].idxmin())
        low_d = str(df.loc[lw_i, "ds"])
        low_px = float(df.loc[lw_i, "adj_close"])
        pk_px = float(df.loc[pk_i, "adj_close"])
        ig_px = float(df.loc[ig_i, "adj_close"])
        pre_ig_i = max(0, ig_i - 1)
        pre_ig_d = str(df.loc[pre_ig_i, "ds"])

        run = df.loc[ig_i:pk_i].copy()
        run_all_low = df.loc[lw_i:pk_i].copy()
        zt_cnt = int(run["zt_flag"].sum())
        yizi_cnt = int(run["yizi_flag"].sum())

        # Max consecutive ZT in run
        max_stk, cur_stk = 0, 0
        for z in run["zt_flag"]:
            cur_stk = cur_stk + 1 if z else 0
            if cur_stk > max_stk:
                max_stk = cur_stk

        # Exact first buyable non-yizi day AFTER ign_date (>= 2nd board / T+1 open)
        post_ig = df.loc[ig_i + 1 : pk_i]
        thr_vec = np.array([_limit_thr(c, d) for d in post_ig["ds"]], dtype=float)
        buy_mask = (~post_ig["halt_flag"]) & (~post_ig["yizi_flag"]) & (post_ig["op_ret"] < thr_vec)
        if buy_mask.any():
            fb_i = int(post_ig.index[buy_mask][0])
            fb_d = str(df.loc[fb_i, "ds"])
            fb_open = float(df.loc[fb_i, "adj_open"])
            fb_op_ret = float(df.loc[fb_i, "op_ret"]) * 100.0
            fb_rem_gain = (pk_px / fb_open - 1.0) * 100.0 if fb_open > 0 else np.nan
            yizi_before_fb = int(df.loc[ig_i : fb_i - 1, "yizi_flag"].sum())
        else:
            fb_d, fb_open, fb_op_ret, fb_rem_gain, yizi_before_fb = "UNBUYABLE", np.nan, np.nan, 0.0, yizi_cnt

        # Check IPO debut 003039 first ZT on 03-09 -> count yizi starting from ign_date+1 if ign_date is IPO day
        if c == "003039":
            zt_cnt_fix = int(df.loc[ig_i + 1 : pk_i, "zt_flag"].sum())
        else:
            zt_cnt_fix = zt_cnt

        # Clean Wave-2 audit: T+1 open after w2_sig_d (or w2_sig_d itself if non-yizi open)
        if w2_sig_d is not None and (df["ds"] == w2_sig_d).any():
            w2_i = int(df.index[df["ds"] == w2_sig_d][0])
            # Buyable on w2_sig_d + 1 open (or first non-yizi after w2_sig_d)
            post_w2 = df.loc[w2_i + 1 : pk_i]
            thr_w2 = np.array([_limit_thr(c, d) for d in post_w2["ds"]], dtype=float)
            w2_bm = (~post_w2["halt_flag"]) & (~post_w2["yizi_flag"]) & (post_w2["op_ret"] < thr_w2)
            if w2_bm.any():
                w2b_i = int(post_w2.index[w2_bm][0])
                w2_buy_d = str(df.loc[w2b_i, "ds"])
                w2_open = float(df.loc[w2b_i, "adj_open"])
                w2_gain = (pk_px / w2_open - 1.0) * 100.0
            else:
                w2_buy_d, w2_gain = "NONE", np.nan
        else:
            w2_buy_d, w2_gain = "NONE", np.nan

        # Pre-ignition PIT features at pre_ig_d (ign_date - 1; for IPO 003039, use IPO debut 2021-03-08)
        pit_i = ig_i if c == "003039" else pre_ig_i
        pit_d = str(df.loc[pit_i, "ds"])
        pit_row = df.loc[pit_i]

        fmv = float(pit_row["float_mv_yi"]) if ("float_mv_yi" in pit_row and pd.notna(pit_row["float_mv_yi"])) else float(pit_row.get("float_mv_yi_ad", np.nan))
        rfmv = float(pit_row["real_free_mcap_yi"]) if ("real_free_mcap_yi" in pit_row and pd.notna(pit_row["real_free_mcap_yi"])) else np.nan
        lock10 = float(pit_row["lock_top10_pct"]) if ("lock_top10_pct" in pit_row and pd.notna(pit_row["lock_top10_pct"])) else np.nan

        # Fund counts strictly PIT <= pit_d
        if "fund_cnt_strict_pit" in pit_row and pd.notna(pit_row["fund_cnt_strict_pit"]):
            fc_pit = int(pit_row["fund_cnt_strict_pit"])
            fc_raw = int(pit_row["fund_cnt"]) if pd.notna(pit_row.get("fund_cnt")) else fc_pit
            pm50 = int(pit_row["top50_pm_cnt"]) if pd.notna(pit_row.get("top50_pm_cnt")) else 0
        else:
            # Query historical PIT fund tables for 2019-2020
            fh_s = fh[(fh["c6"] == c) & (fh["avail"] <= pit_d)].sort_values(["report_date", "avail"])
            fc_pit = int(fh_s.iloc[-1]["fund_cnt"]) if not fh_s.empty else 0
            fc_raw = fc_pit
            pm_s = pm[(pm["c6"] == c) & (pm["avail"] <= pit_d)]
            if not pm_s.empty:
                latest_rd = pm_s["report_date"].max()
                pm50 = int(pm_s[pm_s["report_date"] == latest_rd]["fund_code"].nunique())
            else:
                pm50 = 0

        # Margin eligibility
        if "margin_elig" in pit_row and pd.notna(pit_row["margin_elig"]):
            m_elig = bool(pit_row["margin_elig"])
        else:
            m_elig = bool(((mg["c6"] == c) & (mg["avail"] <= pit_d)).any())

        # Prior 20d/60d/120d returns & 120d drawdown at pit_i
        def _ret_lb(k: int) -> float:
            if pit_i - k >= 0 and df.loc[pit_i - k, "adj_close"] > 0:
                return (float(df.loc[pit_i, "adj_close"]) / float(df.loc[pit_i - k, "adj_close"]) - 1.0) * 100.0
            return np.nan

        hi120 = float(df.loc[max(0, pit_i - 120) : pit_i, "adj_close"].max())
        dd120 = (float(df.loc[pit_i, "adj_close"]) / hi120 - 1.0) * 100.0 if hi120 > 0 else np.nan
        amt20_pre = float(df.loc[max(0, pit_i - 19) : pit_i, "amt_yi"].mean())
        ig_amt = float(df.loc[ig_i, "amt_yi"])
        ig_vol_ratio = ig_amt / max(amt20_pre, 0.01)

        # LHB in Wave-1 (ign_date .. min(ign+15, peak)) from SFC for 2021+
        w1_end = min(pk_i, ig_i + 15)
        w1_df = df.loc[ig_i:w1_end]
        if "lhb_listed" in w1_df.columns and w1_df["lhb_listed"].notna().any():
            lhb_sub = w1_df[w1_df["lhb_listed"].fillna(False).astype(bool)]
            yz_net = float(lhb_sub["lhb_youzi_net_yi"].fillna(0).sum()) if not lhb_sub.empty else 0.0
            in_net = float(lhb_sub["lhb_inst_net_yi"].fillna(0).sum()) if not lhb_sub.empty else 0.0
            lasa_avg = float(lhb_sub["lhb_lasa_buy_pct"].mean()) if not lhb_sub.empty else np.nan
        else:
            yz_net, in_net, lasa_avg = np.nan, np.nan, np.nan

        # Regulatory / abnormal / zdjk events during [ign_date .. peak_date]
        rt_sub = rt_all[rt_all["sec_code"].isin(alts) & (rt_all["ds"] >= ign_d) & (rt_all["ds"] <= peak_d)]
        cn_cnt = con_cn.execute(
            f"SELECT COUNT(*) FROM notices WHERE sec_code IN ({','.join(['?']*len(alts))}) AND trade_date_avail BETWEEN ? AND ? AND (title LIKE '%异常%' OR title LIKE '%核查%' OR title LIKE '%监管%' OR title LIKE '%关注函%' OR title LIKE '%问询函%')",
            (*alts, ign_d, peak_d),
        ).fetchone()[0]
        zdjk_days = int(run["zdjk_active"].fillna(0).sum()) if "zdjk_active" in run.columns else 0
        halt_gaps = int((pd.to_datetime(run["ds"]).diff().dt.days.fillna(1) >= 6).sum())

        mkt_tag = "30cm_BJ" if c == "830799" else ("20cm" if c.startswith(("300", "301", "688")) else ("SH10" if c.startswith("6") else "SZ10"))

        rows_out.append({
            "year": s["year"],
            "code6": c if c != "830799" else "830799/920799.BJ",
            "mkt_tag": mkt_tag,
            "name": s["name"],
            "archetype": arch,
            "low_date": low_d,
            "low_adj_close": round(low_px, 2),
            "ign_date": ign_d,
            "ign_adj_close": round(ig_px, 2),
            "peak_date": peak_d,
            "peak_adj_close": round(pk_px, 2),
            "tdays_low_to_peak": int(pk_i - lw_i),
            "tdays_ign_to_peak": int(pk_i - ig_i),
            "gain_low_to_peak_pct": round((pk_px / low_px - 1.0) * 100.0, 1),
            "gain_ign_to_peak_pct": round((pk_px / ig_px - 1.0) * 100.0, 1),
            "zt_days_in_run": zt_cnt_fix,
            "max_consec_zt": max_stk,
            "yizi_days_in_run": yizi_cnt,
            "yizi_before_first_buy": yizi_before_fb,
            "first_buy_date": fb_d,
            "first_buy_open_ret_pct": round(fb_op_ret, 2) if np.isfinite(fb_op_ret) else np.nan,
            "first_buy_rem_gain_pct": round(fb_rem_gain, 1),
            "has_clean_wave2": w2_buy_d != "NONE",
            "wave2_sig_date": w2_sig_d or "NONE",
            "wave2_buy_date": w2_buy_d,
            "wave2_rem_gain_pct": round(w2_gain, 1) if np.isfinite(w2_gain) else np.nan,
            "pre_ign_float_mv_yi": round(fmv, 2) if np.isfinite(fmv) else np.nan,
            "pre_ign_real_free_mv_yi": round(rfmv, 2) if np.isfinite(rfmv) else np.nan,
            "pre_ign_lock_top10_pct": round(lock10, 1) if np.isfinite(lock10) else np.nan,
            "pre_ign_fund_cnt_strict_pit": fc_pit,
            "pre_ign_fund_cnt_raw": fc_raw,
            "pre_ign_top50_pm_cnt": pm50,
            "pre_ign_ret_20d_pct": round(_ret_lb(20), 1),
            "pre_ign_ret_60d_pct": round(_ret_lb(60), 1),
            "pre_ign_ret_120d_pct": round(_ret_lb(120), 1),
            "pre_ign_dd_120d_pct": round(dd120, 1),
            "pre_ign_amt20_yi": round(amt20_pre, 2),
            "ign_amt_yi": round(ig_amt, 2),
            "ign_vol_ratio": round(ig_vol_ratio, 2),
            "margin_elig": m_elig,
            "lhb_w1_youzi_net_yi": round(yz_net, 2) if np.isfinite(yz_net) else np.nan,
            "lhb_w1_inst_net_yi": round(in_net, 2) if np.isfinite(in_net) else np.nan,
            "lhb_w1_lasa_buy_pct": round(lasa_avg, 1) if np.isfinite(lasa_avg) else np.nan,
            "reg_tox_notices_cnt": int(len(rt_sub)),
            "cninfo_reg_alerts_cnt": int(cn_cnt),
            "zdjk_days_in_run": zdjk_days,
            "halt_events_in_run": halt_gaps,
        })

    con_cn.close()
    out_df = pd.DataFrame(rows_out)
    out_path = OUT_DIR / "19_monsters_dna.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    cols_show = [
        "year", "code6", "name", "ign_date", "first_buy_date", "yizi_days_in_run",
        "first_buy_rem_gain_pct", "wave2_buy_date", "wave2_rem_gain_pct",
        "pre_ign_real_free_mv_yi", "pre_ign_float_mv_yi", "pre_ign_fund_cnt_strict_pit",
        "pre_ign_amt20_yi", "archetype"
    ]
    print(out_df[cols_show].to_string(index=False))
    print(f"\nSaved {len(out_df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
