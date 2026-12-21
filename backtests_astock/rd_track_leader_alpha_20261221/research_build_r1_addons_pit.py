#!/usr/bin/env python3
"""Build Track R1-discovered strict-PIT addon events (Track R2 extension).

ZERO traditional financial ratios used: ONLY deducted/parent Net Profit change & notices.
Outputs:
  - research_r1_addons_5y_pit.parquet
    (E1d_DEDUCT_TURN, E2d_DEDUCT_ACCEL, E2e_PARENT_FAKE_BEAT, E2f_DEDUCT_HIDDEN_BEAT,
     E9_OVERHANG_CLEAR, E_NEG_WARN)
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from research_build_event_archetypes_pit import (
    DATA_DIR,
    OUT_DIR,
    START_DATE,
    dedup_cooldown,
    load_trading_calendar,
    map_to_avail_td,
    norm_code6,
)

ADDONS_PATH = OUT_DIR / "research_r1_addons_5y_pit.parquet"

_RE_E9 = re.compile(
    r"减持计划.{0,6}(实施完毕|完成|届满)|"
    r"减持(股份)?(计划)?(实施完毕|期限届满|时间届满|完毕|完成)|"
    r"员工持股计划.{0,14}(出售完毕|清算完毕|终止暨清算)"
)
_RE_E9_BAD = re.compile(
    r"法律意见书|核查意见|未.{0,4}减持|拟减持|预披露|提前终止|减持计划公告|进展|变更|调整|延期|不减持承诺"
)


def extract_deduct_and_neg(cal: np.ndarray, cal_map: dict) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    # 1. Preannounce: 扣非 + 负向报忧
    pre_cols = [
        "SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE",
        "PREDICT_TYPE", "ADD_AMP_LOWER", "notice_date_imputed",
    ]
    pre = pd.read_parquet(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", columns=pre_cols)
    pre = pre[pre["notice_date_imputed"].fillna(0).astype(int) == 0].copy()
    pre["raw_date"] = pre["NOTICE_DATE"].astype(str).str[:10]
    pre = pre[pre["raw_date"] >= START_DATE].copy()
    pre["code6"] = norm_code6(pre["SECURITY_CODE"])
    pre["trade_date"] = map_to_avail_td(pre["raw_date"], cal)
    pre = pre.dropna(subset=["trade_date"]).copy()
    fin = pre["PREDICT_FINANCE"].astype(str)

    # Deducted NP preannounce
    pd_df = pre[fin.str.contains("扣除非经常性损益后的净利润", na=False)].copy()
    pd_df = pd_df.drop_duplicates(["code6", "trade_date", "REPORT_DATE"], keep="first")
    dt1 = pd_df[pd_df["PREDICT_TYPE"] == "扭亏"]
    if not dt1.empty:
        amp = pd.to_numeric(dt1["ADD_AMP_LOWER"], errors="coerce").fillna(100.0).clip(-500, 1000)
        rows.append(pd.DataFrame({
            "trade_date": dt1["trade_date"], "code6": dt1["code6"],
            "archetype": "E1d_DEDUCT_TURN", "sub_type": "E1d_PREANN_DEDUCT_TURN",
            "strength": amp.astype(float), "source": "preannounce_deduct",
            "detail": "rpt=" + dt1["REPORT_DATE"].astype(str).str[:10],
            "raw_date": dt1["raw_date"],
        }))
    amp_lo = pd.to_numeric(pd_df["ADD_AMP_LOWER"], errors="coerce")
    dt2 = pd_df[pd_df["PREDICT_TYPE"].isin(["预增", "略增"]) & (amp_lo >= 50.0)]
    if not dt2.empty:
        s2 = pd.to_numeric(dt2["ADD_AMP_LOWER"], errors="coerce").clip(50, 1000)
        rows.append(pd.DataFrame({
            "trade_date": dt2["trade_date"], "code6": dt2["code6"],
            "archetype": "E2d_DEDUCT_ACCEL", "sub_type": "E2d_PREANN_DEDUCT_SURGE",
            "strength": s2.astype(float), "source": "preannounce_deduct",
            "detail": "amp_lo=" + s2.round(1).astype(str),
            "raw_date": dt2["raw_date"],
        }))

    # Negative warning preannounce (prefer 归母/扣非)
    pn_df = pre[fin.str.contains("归属于上市公司股东的净利润|扣除非经常性损益后的净利润", na=False)].copy()
    pn_df = pn_df.drop_duplicates(["code6", "trade_date", "REPORT_DATE", "PREDICT_TYPE"], keep="first")
    neg_sev = pn_df[pn_df["PREDICT_TYPE"].isin(["预减", "首亏", "续亏", "增亏"])]
    if not neg_sev.empty:
        rows.append(pd.DataFrame({
            "trade_date": neg_sev["trade_date"], "code6": neg_sev["code6"],
            "archetype": "E_NEG_WARN", "sub_type": "E_NEG_PREANN_SEVERE",
            "strength": -1.0, "source": "preannounce",
            "detail": "type=" + neg_sev["PREDICT_TYPE"].astype(str),
            "raw_date": neg_sev["raw_date"],
        }))
    neg_m = pn_df[pn_df["PREDICT_TYPE"] == "略减"]
    if not neg_m.empty:
        rows.append(pd.DataFrame({
            "trade_date": neg_m["trade_date"], "code6": neg_m["code6"],
            "archetype": "E_NEG_WARN", "sub_type": "E_NEG_PREANN_MILD",
            "strength": -0.5, "source": "preannounce",
            "detail": "type=略减",
            "raw_date": neg_m["raw_date"],
        }))

    # 2. Three statements: ONLY notice date + PARENT_NETPROFIT + DEDUCT_PARENT_NETPROFIT + np_yoy
    st_cols = ["code", "report_date", "NOTICE_DATE_MIN", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "np_yoy"]
    st = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=st_cols)
    st["code6"] = norm_code6(st["code"])
    st["rpt_dt"] = pd.to_datetime(st["report_date"], errors="coerce")
    st = st.dropna(subset=["rpt_dt"]).copy()
    st["fy"] = st["rpt_dt"].dt.year
    st["qm"] = st["rpt_dt"].dt.month
    st = st[st["qm"].isin([3, 6, 9, 12])].copy()
    st["q"] = st["qm"] // 3
    st["np"] = pd.to_numeric(st["PARENT_NETPROFIT"], errors="coerce")
    st["dnp"] = pd.to_numeric(st["DEDUCT_PARENT_NETPROFIT"], errors="coerce")
    st["np_yoy"] = pd.to_numeric(st["np_yoy"], errors="coerce")
    st["raw_date"] = st["NOTICE_DATE_MIN"].astype(str).str[:10]
    st = st.sort_values(["code6", "fy", "q"]).reset_index(drop=True)
    prev_dnp = st.groupby(["code6", "fy"])["dnp"].shift(1)
    prev_q = st.groupby(["code6", "fy"])["q"].shift(1)
    st["q_dnp"] = np.where(st["q"] == 1, st["dnp"], np.where(prev_q == st["q"] - 1, st["dnp"] - prev_dnp, np.nan))
    ly = st[["code6", "fy", "q", "dnp", "q_dnp"]].copy()
    ly["fy"] = ly["fy"] + 1
    ly = ly.rename(columns={"dnp": "dnp_ly", "q_dnp": "q_dnp_ly"})
    st = st.merge(ly, on=["code6", "fy", "q"], how="left")
    st["dnp_yoy"] = np.where((st["dnp_ly"].notna()) & (st["dnp_ly"].abs() > 1e5),
                             (st["dnp"] - st["dnp_ly"]) / st["dnp_ly"].abs(), np.nan)
    st["q_dnp_yoy"] = np.where((st["q_dnp_ly"].notna()) & (st["q_dnp_ly"].abs() > 1e5),
                               (st["q_dnp"] - st["q_dnp_ly"]) / st["q_dnp_ly"].abs(), np.nan)
    st["dyoy_l1"] = st.groupby("code6")["dnp_yoy"].shift(1)
    st["dyoy_l2"] = st.groupby("code6")["dnp_yoy"].shift(2)
    st["qdyoy_l1"] = st.groupby("code6")["q_dnp_yoy"].shift(1)
    st = st[st["raw_date"] >= START_DATE].copy()
    st["trade_date"] = map_to_avail_td(st["raw_date"], cal)
    st = st.dropna(subset=["trade_date"]).copy()

    # E1d: Deducted NP turnaround OR 2-quarter negative -> >=+30% inflection
    c_dt = ((st["dnp"] > 0) & (st["dnp_ly"] < 0)) | ((st["q_dnp"] > 0) & (st["q_dnp_ly"] < 0)) | (
        (st["dyoy_l1"] < 0) & (st["dyoy_l2"] < 0) & (st["dnp_yoy"] >= 0.30) & (st["dnp"] > 0)
    )
    b1 = st[c_dt]
    if not b1.empty:
        s = (b1["dnp_yoy"].fillna(1.0) * 100.0).clip(0, 1000)
        rows.append(pd.DataFrame({
            "trade_date": b1["trade_date"], "code6": b1["code6"],
            "archetype": "E1d_DEDUCT_TURN", "sub_type": "E1d_STMT_DEDUCT_TURN",
            "strength": s.astype(float), "source": "three_statements_deduct",
            "detail": "rpt=" + b1["rpt_dt"].dt.strftime("%Y-%m-%d"),
            "raw_date": b1["raw_date"],
        }))
    # E2d: Deducted single-quarter accel >= +50% & +30pp
    c_da = (st["q_dnp"] > 0) & (st["q_dnp_ly"] > 0) & (st["q_dnp_yoy"] >= 0.50) & ((st["q_dnp_yoy"] - st["qdyoy_l1"]) >= 0.30)
    b2 = st[c_da]
    if not b2.empty:
        s = (b2["q_dnp_yoy"] * 100.0).clip(50, 1000)
        rows.append(pd.DataFrame({
            "trade_date": b2["trade_date"], "code6": b2["code6"],
            "archetype": "E2d_DEDUCT_ACCEL", "sub_type": "E2d_STMT_DEDUCT_ACCEL_Q",
            "strength": s.astype(float), "source": "three_statements_deduct",
            "detail": "q_dyoy=" + s.round(1).astype(str),
            "raw_date": b2["raw_date"],
        }))
    # E2e: Fake beat (Parent >= +50% while Deducted < 0%)
    c_fb = (st["np_yoy"] >= 0.50) & (st["dnp_yoy"] < 0.0)
    b_fb = st[c_fb]
    if not b_fb.empty:
        rows.append(pd.DataFrame({
            "trade_date": b_fb["trade_date"], "code6": b_fb["code6"],
            "archetype": "E2e_PARENT_FAKE_BEAT", "sub_type": "E2e_PARENT_FAKE_BEAT",
            "strength": (b_fb["np_yoy"] * 100.0).clip(50, 1000).astype(float),
            "source": "three_statements_deduct",
            "detail": "p=" + (b_fb["np_yoy"] * 100).round(0).astype(str) + ";d=" + (b_fb["dnp_yoy"] * 100).round(0).astype(str),
            "raw_date": b_fb["raw_date"],
        }))
    # E2f: Hidden beat (Parent < 0% while Deducted >= +30%)
    c_hb = (st["np_yoy"] < 0.0) & (st["dnp_yoy"] >= 0.30) & (st["dnp"] > 0)
    b_hb = st[c_hb]
    if not b_hb.empty:
        rows.append(pd.DataFrame({
            "trade_date": b_hb["trade_date"], "code6": b_hb["code6"],
            "archetype": "E2f_DEDUCT_HIDDEN_BEAT", "sub_type": "E2f_DEDUCT_HIDDEN_BEAT",
            "strength": (b_hb["dnp_yoy"] * 100.0).clip(30, 1000).astype(float),
            "source": "three_statements_deduct",
            "detail": "p=" + (b_hb["np_yoy"] * 100).round(0).astype(str) + ";d=" + (b_hb["dnp_yoy"] * 100).round(0).astype(str),
            "raw_date": b_hb["raw_date"],
        }))
    # E_NEG_DEDUCT_DROP20: deducted NP YoY < -20%
    c_nd = st["dnp_yoy"] < -0.20
    b_nd = st[c_nd]
    if not b_nd.empty:
        rows.append(pd.DataFrame({
            "trade_date": b_nd["trade_date"], "code6": b_nd["code6"],
            "archetype": "E_NEG_WARN", "sub_type": "E_NEG_DEDUCT_DROP20",
            "strength": (b_nd["dnp_yoy"] * 100.0).clip(-1000, -20).astype(float),
            "source": "three_statements_deduct",
            "detail": "dyoy=" + (b_nd["dnp_yoy"] * 100).round(1).astype(str),
            "raw_date": b_nd["raw_date"],
        }))

    out = pd.concat(rows, ignore_index=True)
    return dedup_cooldown(out, cal_map, cooldown_td=5)


def extract_e9_overhang(cal: np.ndarray, cal_map: dict) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    sql = """
    SELECT sec_code, title, trade_date_avail FROM notices
    WHERE trade_date_avail >= '2021-01-04' AND trade_date_avail <= '2026-12-18'
      AND (title LIKE '%减持%完毕%' OR title LIKE '%减持%完成%' OR title LIKE '%减持%届满%'
           OR title LIKE '%出售完毕%' OR title LIKE '%清算完毕%')
    """
    df = pd.read_sql(sql, con)
    con.close()
    df["code6"] = norm_code6(df["sec_code"])
    df = df[df["code6"].str.match(r"^(00|30|60|68)\d{4}$")].copy()
    df["trade_date"] = map_to_avail_td(df["trade_date_avail"], cal)
    df = df.dropna(subset=["trade_date"]).copy()
    recs = []
    for t, td, c, rd in zip(df["title"].astype(str), df["trade_date"], df["code6"], df["trade_date_avail"].astype(str).str[:10]):
        if _RE_E9.search(t) and not _RE_E9_BAD.search(t):
            sc = 2.0 if ("员工持股" in t or "出售完毕" in t or "清算完毕" in t) else 1.0
            sub = "E9b_ESOP_CLEAR" if "员工持股" in t else "E9a_REDUCE_DONE"
            recs.append((td, c, "E9_OVERHANG_CLEAR", sub, sc, "cninfo_notice", t[:80], rd))
    out = pd.DataFrame(recs, columns=pd.Index(["trade_date", "code6", "archetype", "sub_type", "strength", "source", "detail", "raw_date"]))
    return dedup_cooldown(out, cal_map, cooldown_td=45)


def main() -> None:
    cal = load_trading_calendar()
    cal_map = {pd.Timestamp(d): i for i, d in enumerate(cal)}
    d1 = extract_deduct_and_neg(cal, cal_map)
    d2 = extract_e9_overhang(cal, cal_map)
    out = pd.concat([d1, d2], ignore_index=True)
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    out = out.sort_values(["trade_date", "code6", "archetype"]).reset_index(drop=True)
    out.to_parquet(ADDONS_PATH, index=False)
    out["yr"] = out["trade_date"].dt.year.astype(str)
    print(f"SAVED addons={len(out)}")
    print(out.groupby(["sub_type", "yr"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
