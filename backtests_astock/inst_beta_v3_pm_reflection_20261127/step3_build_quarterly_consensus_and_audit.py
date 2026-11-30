#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_build_quarterly_consensus_and_audit.py
Aggregate quarterly Top-50 PM stock consensus & SW2/SW3 industry net-add rankings (2016-Q1..2026-Q3)
under BOTH pool definitions:
  1) curr_year_top50: funds ranking Top 50 in calendar year Y (retrospective reflection pool)
  2) prev_year_top50_pit: funds ranking Top 50 in calendar year Y-1 (strict PIT zero-lookahead pool)
Joins PIT Shenwan industry mapping from sw_2021_pit_clean.parquet (+ SW2014 fallback) and unified SW2021.
Runs full data quality checks and classic mega-wave verification (2020-2026).
"""
from __future__ import annotations

import json
import os
import sys
import time

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

import numpy as np
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = f"{ROOT}/sim-portfolio/data"
OUT_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_v3_pm_reflection_20261127"
SW_PARQ = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet"

SW2014_P4 = {
    "1104": ("农林牧渔", "养殖业"), "1105": ("农林牧渔", "农业综合Ⅱ"), "1106": ("农林牧渔", "渔业"), "1107": ("农林牧渔", "种植业"),
    "2101": ("石油石化", "油气开采Ⅱ"), "2102": ("煤炭", "煤炭开采"), "2103": ("钢铁", "普钢"), "2104": ("石油石化", "油服工程"),
    "2201": ("石油石化", "炼化及贸易"), "2203": ("基础化工", "化学制品"), "2204": ("基础化工", "化学纤维"), "2205": ("基础化工", "塑料"),
    "2206": ("基础化工", "橡胶"), "2207": ("基础化工", "化学原料"), "2301": ("钢铁", "普钢"), "2302": ("钢铁", "特钢Ⅱ"),
    "2401": ("有色金属", "工业金属"), "2402": ("基础化工", "非金属材料Ⅱ"), "2405": ("有色金属", "小金属"),
    "2501": ("建筑材料", "水泥"), "2502": ("建筑装饰", "专业工程"), "2601": ("机械设备", "通用设备"), "2602": ("机械设备", "专用设备"),
    "2603": ("机械设备", "轨交设备Ⅱ"), "2604": ("电力设备", "电网设备"), "2605": ("机械设备", "工程机械"),
    "2701": ("电子", "半导体"), "2702": ("电子", "元件"), "2705": ("电子", "消费电子"), "2801": ("汽车", "乘用车"),
    "2802": ("汽车", "汽车零部件"), "2803": ("汽车", "汽车服务"), "3101": ("汽车", "商用车"), "3102": ("汽车", "汽车零部件"),
    "3103": ("国防军工", "航空装备Ⅱ"), "3104": ("汽车", "摩托车及其他"), "3201": ("通信", "通信设备"), "3202": ("计算机", "软件开发"),
    "3301": ("家用电器", "白色家电"), "3401": ("食品饮料", "白酒Ⅱ"), "3402": ("食品饮料", "饮料乳品"),
    "3403": ("食品饮料", "食品加工"), "3404": ("食品饮料", "调味发酵品Ⅱ"), "3501": ("纺织服饰", "纺织制造"), "3502": ("纺织服饰", "服装家纺"),
    "3601": ("轻工制造", "造纸"), "3602": ("轻工制造", "包装印刷"), "3603": ("轻工制造", "家居用品"), "3604": ("社会服务", "专业服务"),
    "3701": ("医药生物", "化学制药"), "3703": ("医药生物", "中药Ⅱ"), "3704": ("医药生物", "生物制品"),
    "3705": ("医药生物", "医疗器械"), "3706": ("医药生物", "医疗服务"), "4101": ("公用事业", "电力"),
    "4102": ("环保", "环境治理"), "4104": ("环保", "环保设备Ⅱ"), "4201": ("交通运输", "铁路公路"), "4202": ("交通运输", "航运港口"),
    "4203": ("交通运输", "航空机场"), "4204": ("交通运输", "航运港口"), "4205": ("交通运输", "物流"), "4206": ("交通运输", "铁路公路"),
    "4207": ("交通运输", "航空机场"), "4208": ("交通运输", "物流"), "4302": ("房地产", "房地产开发"),
    "4401": ("银行", "股份制银行Ⅱ"), "4402": ("非银金融", "保险Ⅱ"), "4403": ("非银金融", "证券Ⅱ"), "4404": ("非银金融", "多元金融"),
    "4501": ("商贸零售", "一般零售"), "4505": ("商贸零售", "贸易Ⅱ"), "4601": ("社会服务", "酒店餐饮"),
    "4602": ("社会服务", "旅游及景区"), "4603": ("社会服务", "专业服务"), "4604": ("社会服务", "教育"), "4605": ("社会服务", "专业服务"),
    "4701": ("通信", "通信服务"), "4702": ("传媒", "影视院线"), "4703": ("计算机", "IT服务Ⅱ"), "4704": ("传媒", "广告营销"),
    "4801": ("银行", "股份制银行Ⅱ"), "4903": ("非银金融", "证券Ⅱ"), "6203": ("建筑装饰", "装修装饰Ⅱ"), "6205": ("建筑装饰", "基础建设"),
    "6302": ("电力设备", "电机Ⅱ"), "6303": ("电力设备", "其他电源设备Ⅱ"), "6304": ("电力设备", "电池"),
    "6401": ("机械设备", "通用设备"), "6402": ("机械设备", "专用设备"), "6403": ("机械设备", "自动化设备"), "6404": ("机械设备", "工程机械"),
    "7101": ("计算机", "计算机设备"), "7102": ("计算机", "软件开发"), "7201": ("传媒", "出版"), "7202": ("传媒", "游戏Ⅱ"),
    "7203": ("传媒", "影视院线"), "7301": ("通信", "通信服务"), "7302": ("通信", "通信设备"),
}
SW_P2 = {
    "11": "农林牧渔", "22": "基础化工", "23": "钢铁", "24": "有色金属", "27": "电子", "28": "汽车", "33": "家用电器",
    "34": "食品饮料", "35": "纺织服饰", "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
    "43": "房地产", "45": "商贸零售", "46": "社会服务", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工", "71": "计算机", "72": "传媒",
    "73": "通信", "74": "煤炭", "75": "石油石化", "76": "环保", "77": "美容护理",
}


def build_sw_lookup() -> tuple[dict[str, list[tuple[str, str, str, str, str]]], dict[str, tuple[str, str, str]]]:
    sw = pd.read_parquet(SW_PARQ)
    sw["code"] = sw["code"].astype(str).str.strip().str.zfill(6)
    sw["ic"] = sw["industry_code"].astype(str).str.strip()

    # Unified latest SW2021 classification per stock
    sw21_rows = sw[sw["is_sw2021"]].sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")
    sw21_map = {
        r.code: (str(r.sw1), str(r.sw2), str(r.sw3))
        for r in sw21_rows.itertuples(index=False)
    }

    # PIT interval lookup
    pit_intervals: dict[str, list[tuple[str, str, str, str, str]]] = {}
    for r in sw.sort_values(["code", "start_date"]).itertuples(index=False):
        s_dt = str(r.start_date)[:10]
        e_dt = str(r.end_date)[:10] if pd.notna(r.end_date) and r.end_date else "2099-12-31"
        if pd.notna(r.sw1) and r.sw1:
            s1, s2, s3 = str(r.sw1), str(r.sw2), str(r.sw3)
        else:
            a, b = SW2014_P4.get(r.ic[:4], (SW_P2.get(r.ic[:2], "未知"), SW_P2.get(r.ic[:2], "未知")))
            s1, s2, s3 = a, b, b
        pit_intervals.setdefault(r.code, []).append((s_dt, e_dt, s1, s2, s3))
    return pit_intervals, sw21_map


def lookup_sw(code: str, report_date: str, pit_intervals: dict, sw21_map: dict) -> tuple[str, str, str, str, str, str]:
    s1 = s2 = s3 = "未知"
    for s_dt, e_dt, a, b, c in pit_intervals.get(code, []):
        if s_dt <= report_date <= e_dt:
            s1, s2, s3 = a, b, c
            break
    if s1 == "未知" and code in sw21_map:
        s1, s2, s3 = sw21_map[code]
    u1, u2, u3 = sw21_map.get(code, (s1, s2, s3))
    return s1, s2, s3, u1, u2, u3


def all_quarters_2016_2026() -> list[str]:
    qs = []
    for y in range(2016, 2027):
        max_q = 3 if y == 2026 else 4
        for q in range(1, max_q + 1):
            qs.append(f"{y}-Q{q}")
    return qs


def quarter_dates(q_str: str) -> tuple[str, str]:
    yr = int(q_str[:4])
    q = int(q_str[-1])
    if q == 1:
        return f"{yr}-03-31", f"{yr}-05-01"
    if q == 2:
        return f"{yr}-06-30", f"{yr}-08-01"
    if q == 3:
        return f"{yr}-09-30", f"{yr}-11-01"
    return f"{yr}-12-31", f"{yr + 1}-01-25"


def main():
    t0 = time.time()
    roster = pd.read_parquet(f"{DATA_DIR}/top50_pm_roster_by_year_2016_2026.parquet")
    aux15 = pd.read_parquet(f"{OUT_DIR}/aux_2015_top50_pm_roster.parquet")
    hold_main = pd.read_parquet(f"{DATA_DIR}/top50_pm_holdings_2016_2026_pit.parquet")
    hold_aux15 = pd.read_parquet(f"{OUT_DIR}/aux_2015_pm_holdings_pit.parquet")

    # Combine holdings deduplicating by (fund_code, quarter, stock_code)
    hold_all = pd.concat([hold_main, hold_aux15], ignore_index=True)
    hold_all = hold_all.drop_duplicates(subset=["fund_code", "quarter", "stock_code"], keep="first").reset_index(drop=True)

    roster_all = pd.concat([roster, aux15], ignore_index=True)
    pool_by_year = {int(y): set(g["fund_code"]) for y, g in roster_all.groupby("year")}
    fund_name_map = roster_all.drop_duplicates("fund_code", keep="last").set_index("fund_code")["fund_name"].to_dict()

    pit_intervals, sw21_map = build_sw_lookup()

    # Keep only A-shares for A-share stock & SW industry consensus
    hold_a = hold_all[hold_all["is_ashare"]].copy()

    quarters = all_quarters_2016_2026()
    assert len(quarters) == 43, f"Expected 43 quarters, got {len(quarters)}"

    consensus_rows = []
    for q_str in quarters:
        yr = int(q_str[:4])
        q_num = int(q_str[-1])
        rdate_def, pit_def = quarter_dates(q_str)
        sub_q = hold_a[hold_a["quarter"] == q_str]

        for pool_type, pool_yr in (("curr_year_top50", yr), ("prev_year_top50_pit", yr - 1)):
            pool_codes = pool_by_year.get(pool_yr, set())
            df_p = sub_q[sub_q["fund_code"].isin(pool_codes)].copy()
            n_filed = int(df_p["fund_code"].nunique())
            if df_p.empty:
                continue

            for stk, g in df_p.groupby("stock_code", sort=False):
                # Representative name & report date
                stk_name = str(g["stock_name"].mode().iloc[0]) if not g["stock_name"].mode().empty else str(g["stock_name"].iloc[0])
                rdate = str(g["report_date"].iloc[0]) if pd.notna(g["report_date"].iloc[0]) else rdate_def
                s1, s2, s3, u1, u2, u3 = lookup_sw(stk, rdate, pit_intervals, sw21_map)

                g_sorted = g.sort_values("nav_weight_pct", ascending=False)
                top3 = "; ".join(
                    f"{fund_name_map.get(r.fund_code, r.fund_name)}({r.nav_weight_pct:.2f}%)"
                    for r in g_sorted.head(3).itertuples(index=False)
                    if pd.notna(r.nav_weight_pct)
                )

                n_hold = int(g["fund_code"].nunique())
                n_new = int(g["is_new_entry"].sum())
                n_heavy = int(g["is_heavy_add"].sum())
                n_new_heavy = int(g["is_new_or_heavy_add"].sum())
                w_sum = float(g["nav_weight_pct"].fillna(0.0).sum())
                w_avg = float(g["nav_weight_pct"].mean()) if g["nav_weight_pct"].notna().any() else 0.0
                w_max = float(g["nav_weight_pct"].max()) if g["nav_weight_pct"].notna().any() else 0.0
                w_chg_sum = float(g.loc[g["has_prev_q_filing"], "weight_chg_pp"].fillna(0.0).sum())
                mv_sum = float(g["mv_wan"].fillna(0.0).sum())
                sh_sum = float(g["shares_wan"].fillna(0.0).sum())

                consensus_rows.append(
                    {
                        "pool_type": pool_type,
                        "quarter": q_str,
                        "year": yr,
                        "q_num": q_num,
                        "report_date": rdate,
                        "pit_avail_date": pit_def,
                        "stock_code": stk,
                        "stock_name": stk_name,
                        "sw1": s1,
                        "sw2": s2,
                        "sw3": s3,
                        "sw1_2021": u1,
                        "sw2_2021": u2,
                        "sw3_2021": u3,
                        "n_pool_funds_filed": n_filed,
                        "n_top_pm_hold": n_hold,
                        "n_top_pm_new_entry": n_new,
                        "n_top_pm_heavy_add": n_heavy,
                        "n_top_pm_new_or_heavy_add": n_new_heavy,
                        "sum_nav_weight": round(w_sum, 4),
                        "avg_nav_weight": round(w_avg, 4),
                        "max_nav_weight": round(w_max, 4),
                        "sum_weight_chg_pp": round(w_chg_sum, 4),
                        "sum_mv_wan": round(mv_sum, 2),
                        "sum_shares_wan": round(sh_sum, 2),
                        "top_holding_funds": top3,
                    }
                )

    df_cons = pd.DataFrame(consensus_rows).sort_values(
        ["pool_type", "quarter", "n_top_pm_hold", "sum_nav_weight"],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)

    out_cons = f"{OUT_DIR}/top50_pm_quarterly_consensus_2016_2026.parquet"
    df_cons.to_parquet(out_cons, index=False, compression="snappy")

    # Industry Top-5 summary (using sw2_2021 & sw3_2021 so cross-decade names are unified, plus PIT sw2)
    ind_rows = []
    for (pt, q_str, sw2_name), g in df_cons.groupby(["pool_type", "quarter", "sw2_2021"], sort=False):
        if sw2_name == "未知":
            continue
        top_stks = ", ".join(
            f"{r.stock_name}({r.stock_code}:hold{r.n_top_pm_hold}/add{r.n_top_pm_new_or_heavy_add})"
            for r in g.sort_values(["n_top_pm_new_or_heavy_add", "n_top_pm_hold", "sum_nav_weight"], ascending=False).head(3).itertuples(index=False)
        )
        ind_rows.append(
            {
                "pool_type": pt,
                "quarter": q_str,
                "year": int(q_str[:4]),
                "sw1_2021": str(g["sw1_2021"].mode().iloc[0]),
                "sw2_2021": sw2_name,
                "n_stocks": int(g["stock_code"].nunique()),
                "sum_pm_hold_slots": int(g["n_top_pm_hold"].sum()),
                "sum_new_entry": int(g["n_top_pm_new_entry"].sum()),
                "sum_heavy_add": int(g["n_top_pm_heavy_add"].sum()),
                "sum_new_or_heavy_add": int(g["n_top_pm_new_or_heavy_add"].sum()),
                "sum_nav_weight": round(float(g["sum_nav_weight"].sum()), 2),
                "sum_weight_chg_pp": round(float(g["sum_weight_chg_pp"].sum()), 2),
                "top3_stocks": top_stks,
            }
        )

    df_ind = pd.DataFrame(ind_rows).sort_values(
        ["pool_type", "quarter", "sum_new_or_heavy_add", "sum_weight_chg_pp", "sum_nav_weight"],
        ascending=[True, True, False, False, False],
    ).reset_index(drop=True)
    df_ind["rank_in_quarter"] = df_ind.groupby(["pool_type", "quarter"]).cumcount() + 1
    df_ind_top5 = df_ind[df_ind["rank_in_quarter"] <= 5].copy().reset_index(drop=True)
    df_ind_top5.to_parquet(f"{OUT_DIR}/top50_pm_quarterly_industry_top5_2016_2026.parquet", index=False, compression="snappy")
    df_ind_top5.to_csv(f"{OUT_DIR}/top50_pm_quarterly_industry_top5_2016_2026.csv", index=False, encoding="utf-8-sig")

    # SW3 Top-5 summary as well
    ind3_rows = []
    for (pt, q_str, sw3_name), g in df_cons.groupby(["pool_type", "quarter", "sw3_2021"], sort=False):
        if sw3_name == "未知":
            continue
        top_stks = ", ".join(
            f"{r.stock_name}({r.stock_code}:hold{r.n_top_pm_hold}/add{r.n_top_pm_new_or_heavy_add})"
            for r in g.sort_values(["n_top_pm_new_or_heavy_add", "n_top_pm_hold", "sum_nav_weight"], ascending=False).head(3).itertuples(index=False)
        )
        ind3_rows.append(
            {
                "pool_type": pt,
                "quarter": q_str,
                "year": int(q_str[:4]),
                "sw2_2021": str(g["sw2_2021"].mode().iloc[0]),
                "sw3_2021": sw3_name,
                "sum_pm_hold_slots": int(g["n_top_pm_hold"].sum()),
                "sum_new_or_heavy_add": int(g["n_top_pm_new_or_heavy_add"].sum()),
                "sum_nav_weight": round(float(g["sum_nav_weight"].sum()), 2),
                "sum_weight_chg_pp": round(float(g["sum_weight_chg_pp"].sum()), 2),
                "top3_stocks": top_stks,
            }
        )
    df_ind3 = pd.DataFrame(ind3_rows).sort_values(
        ["pool_type", "quarter", "sum_new_or_heavy_add", "sum_weight_chg_pp", "sum_nav_weight"],
        ascending=[True, True, False, False, False],
    ).reset_index(drop=True)
    df_ind3["rank_in_quarter"] = df_ind3.groupby(["pool_type", "quarter"]).cumcount() + 1
    df_ind3[df_ind3["rank_in_quarter"] <= 5].to_parquet(
        f"{OUT_DIR}/top50_pm_quarterly_sw3_top5_2016_2026.parquet", index=False, compression="snappy"
    )

    # Quality & classic mega-wave audit
    curr = df_cons[df_cons["pool_type"] == "curr_year_top50"]
    audit = {
        "roster_rows": int(len(roster)),
        "roster_years": sorted(roster["year"].unique().tolist()),
        "roster_unique_funds": int(roster["fund_code"].nunique()),
        "holdings_rows": int(len(hold_main)),
        "holdings_quarters": sorted(hold_main["quarter"].unique().tolist()),
        "holdings_ashare_rows": int(hold_main["is_ashare"].sum()),
        "holdings_hk_rows": int((hold_main["market"] == "HK").sum()),
        "holdings_dups": int(hold_main.duplicated(subset=["fund_code", "quarter", "stock_code"]).sum()),
        "consensus_rows": int(len(df_cons)),
        "consensus_quarters_curr": int(curr["quarter"].nunique()),
        "consensus_quarters_prev_pit": int(df_cons[df_cons["pool_type"] == "prev_year_top50_pit"]["quarter"].nunique()),
        "sw_unmapped_pct_in_consensus": round(float((df_cons["sw2_2021"] == "未知").mean() * 100), 2),
        "mega_waves": {},
    }

    wave_checks = {
        "2020_2021_new_energy": (["2020-Q2", "2020-Q3", "2020-Q4", "2021-Q1", "2021-Q2", "2021-Q3"], ["300750", "601012", "300274", "300014"]),
        "2023_ai_optics": (["2023-Q1", "2023-Q2", "2023-Q3"], ["300308", "300502", "300394", "601138"]),
        "2025_q3_q4_leaders": (["2025-Q3", "2025-Q4"], None),
        "2026_q1_q3_leaders": (["2026-Q1", "2026-Q2", "2026-Q3"], None),
    }
    for wname, (qs, codes) in wave_checks.items():
        if codes:
            sub = curr[(curr["quarter"].isin(qs)) & (curr["stock_code"].isin(codes))][
                ["quarter", "stock_code", "stock_name", "n_top_pm_hold", "n_top_pm_new_entry", "n_top_pm_heavy_add", "sum_nav_weight"]
            ].sort_values(["quarter", "n_top_pm_hold"], ascending=[True, False])
            audit["mega_waves"][wname] = sub.to_dict("records")
        else:
            res_q = {}
            for q in qs:
                top10 = curr[curr["quarter"] == q].sort_values(["n_top_pm_hold", "sum_nav_weight"], ascending=False).head(10)[
                    ["stock_code", "stock_name", "sw2_2021", "n_top_pm_hold", "n_top_pm_new_entry", "n_top_pm_heavy_add", "sum_nav_weight"]
                ]
                res_q[q] = top10.to_dict("records")
            audit["mega_waves"][wname] = res_q

    # Annual Top-PM summary (curr_year_top50)
    annual_summary = []
    for yr in range(2016, 2027):
        sub_y = df_ind[(df_ind["pool_type"] == "curr_year_top50") & (df_ind["year"] == yr)]
        top_inds = (
            sub_y.groupby("sw2_2021", as_index=False)[["sum_new_or_heavy_add", "sum_pm_hold_slots", "sum_nav_weight"]]
            .sum()
            .sort_values(["sum_new_or_heavy_add", "sum_nav_weight"], ascending=False)
            .head(5)
        )
        top_stks_y = (
            curr[curr["year"] == yr]
            .groupby(["stock_code", "stock_name", "sw2_2021"], as_index=False)[["n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_nav_weight"]]
            .agg({"n_top_pm_hold": "max", "n_top_pm_new_or_heavy_add": "sum", "sum_nav_weight": "max"})
            .sort_values(["n_top_pm_hold", "sum_nav_weight"], ascending=False)
            .head(8)
        )
        annual_summary.append(
            {
                "year": yr,
                "top5_sw2": top_inds.to_dict("records"),
                "top8_stocks": top_stks_y.to_dict("records"),
            }
        )
    audit["annual_summary"] = annual_summary

    with open(f"{OUT_DIR}/step3_consensus_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(
        f"[STEP3 DONE] consensus={len(df_cons):,} rows (curr_q={audit['consensus_quarters_curr']}, "
        f"prev_pit_q={audit['consensus_quarters_prev_pit']}), sw_unmapped={audit['sw_unmapped_pct_in_consensus']}%, "
        f"elapsed={time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
