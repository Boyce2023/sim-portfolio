#!/usr/bin/env python3
"""Build 5Y strict-PIT fundamental event archetypes (Track R2).

ZERO traditional financial ratios used: only TAM change and Net Profit change.
Outputs:
  - research_event_archetypes_5y_pit.parquet
  - research_stock_event_flags_5y_pit.parquet
  - research_event_build_audit.json
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
OUT_DIR = Path(
    "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/"
    "rd_track_leader_alpha_20261221"
)
START_DATE = "2021-01-04"
END_DATE = "2026-12-18"
EVENTS_PATH = OUT_DIR / "research_event_archetypes_5y_pit.parquet"
FLAGS_PATH = OUT_DIR / "research_stock_event_flags_5y_pit.parquet"
AUDIT_PATH = OUT_DIR / "research_event_build_audit.json"


def load_trading_calendar() -> np.ndarray:
    ad = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db" / "a_daily.parquet", columns=["date"]
    )
    dates = pd.to_datetime(ad["date"]).drop_duplicates().sort_values()
    dates = dates[(dates >= START_DATE) & (dates <= END_DATE)]
    return dates.to_numpy(dtype="datetime64[D]")


def map_to_avail_td(raw_dates: pd.Series, cal: np.ndarray) -> pd.Series:
    dt = pd.to_datetime(raw_dates, errors="coerce").to_numpy(dtype="datetime64[D]")
    idx = np.searchsorted(cal, dt, side="left")
    out = np.full(len(dt), np.datetime64("NaT", "D"), dtype="datetime64[D]")
    ok = (~np.isnat(dt)) & (dt >= cal[0]) & (idx < len(cal))
    out[ok] = cal[idx[ok]]
    return pd.Series(out, index=raw_dates.index)


def norm_code6(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.slice(0, 6).str.zfill(6)


def dedup_cooldown(df: pd.DataFrame, cal_map: dict, cooldown_td: int) -> pd.DataFrame:
    if df.empty or cooldown_td <= 0:
        return df
    df = df.sort_values(["code6", "sub_type", "trade_date", "strength"], ascending=[True, True, True, False]).copy()
    td_idx = df["trade_date"].map(cal_map).to_numpy(dtype=np.int32)
    codes = df["code6"].to_numpy()
    subs = df["sub_type"].to_numpy()
    keep = np.zeros(len(df), dtype=bool)
    last_key = ("", "")
    last_idx = -10**9
    for i in range(len(df)):
        key = (codes[i], subs[i])
        if key != last_key or td_idx[i] - last_idx >= cooldown_td:
            keep[i] = True
            last_key = key
            last_idx = td_idx[i]
    return df.loc[keep].reset_index(drop=True)


def extract_e1_e2(cal: np.ndarray, cal_map: dict) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    pre_cols = [
        "SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE",
        "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "notice_date_imputed",
    ]
    pre = pd.read_parquet(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", columns=pre_cols)
    pre = pre[pre["notice_date_imputed"].fillna(0).astype(int) == 0].copy()
    fin = pre["PREDICT_FINANCE"].astype(str)
    pre = pre[fin.str.contains("归属于上市公司股东的净利润|扣除非经常性损益后的净利润", na=False)].copy()
    pre["is_parent"] = pre["PREDICT_FINANCE"].astype(str).str.contains("归属于上市公司股东的净利润", na=False).astype(int)
    pre["code6"] = norm_code6(pre["SECURITY_CODE"])
    pre["raw_date"] = pre["NOTICE_DATE"].astype(str).str[:10]
    pre = pre[pre["raw_date"] >= START_DATE].copy()
    pre["trade_date"] = map_to_avail_td(pre["raw_date"], cal)
    pre = pre.dropna(subset=["trade_date"]).copy()
    pre = pre.sort_values(["code6", "trade_date", "REPORT_DATE", "is_parent"], ascending=[True, True, True, False])
    pre = pre.drop_duplicates(subset=["code6", "trade_date", "REPORT_DATE"], keep="first")

    t1 = pre[pre["PREDICT_TYPE"] == "扭亏"].copy()
    if not t1.empty:
        amp = pd.to_numeric(t1["ADD_AMP_LOWER"], errors="coerce").fillna(100.0).clip(-500, 1000)
        rows.append(pd.DataFrame({
            "trade_date": t1["trade_date"], "code6": t1["code6"],
            "archetype": "E1_NP_TURNAROUND", "sub_type": "E1a_PREANN_TURN",
            "strength": amp.astype(float), "source": "preannounce",
            "detail": "rpt=" + t1["REPORT_DATE"].astype(str).str[:10] + ";type=扭亏",
            "raw_date": t1["raw_date"],
        }))

    amp_lo = pd.to_numeric(pre["ADD_AMP_LOWER"], errors="coerce")
    t2 = pre[pre["PREDICT_TYPE"].isin(["预增", "略增"]) & (amp_lo >= 50.0)].copy()
    if not t2.empty:
        s2 = pd.to_numeric(t2["ADD_AMP_LOWER"], errors="coerce").clip(50, 1000)
        rows.append(pd.DataFrame({
            "trade_date": t2["trade_date"], "code6": t2["code6"],
            "archetype": "E2_NP_SURGE_ACCEL", "sub_type": "E2a_PREANN_SURGE",
            "strength": s2.astype(float), "source": "preannounce",
            "detail": "rpt=" + t2["REPORT_DATE"].astype(str).str[:10] + ";amp_lo=" + s2.round(1).astype(str),
            "raw_date": t2["raw_date"],
        }))

    # Strict: ONLY load notice date and net profit columns from three_statements
    st_cols = [
        "code", "report_date", "NOTICE_DATE_MIN", "REPORT_TYPE",
        "PARENT_NETPROFIT", "np_yoy",
    ]
    st = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=st_cols)
    st["code6"] = norm_code6(st["code"])
    st["rpt_dt"] = pd.to_datetime(st["report_date"], errors="coerce")
    st = st.dropna(subset=["rpt_dt"]).copy()
    st["fy"] = st["rpt_dt"].dt.year
    st["qm"] = st["rpt_dt"].dt.month
    st = st[st["qm"].isin([3, 6, 9, 12])].copy()
    st["q"] = st["qm"] // 3
    st["np"] = pd.to_numeric(st["PARENT_NETPROFIT"], errors="coerce")
    st["np_yoy"] = pd.to_numeric(st["np_yoy"], errors="coerce")
    st["raw_date"] = st["NOTICE_DATE_MIN"].astype(str).str[:10]
    st = st.sort_values(["code6", "fy", "q"]).reset_index(drop=True)
    # Single-quarter profit via YTD difference within same fiscal year
    prev_np = st.groupby(["code6", "fy"])["np"].shift(1)
    prev_q = st.groupby(["code6", "fy"])["q"].shift(1)
    st["q_np"] = np.where(st["q"] == 1, st["np"], np.where(prev_q == st["q"] - 1, st["np"] - prev_np, np.nan))
    # Prior year same period lookup (fy-1, q)
    ly = st[["code6", "fy", "q", "np", "q_np"]].copy()
    ly["fy"] = ly["fy"] + 1
    ly = ly.rename(columns={"np": "np_ly", "q_np": "q_np_ly"})
    st = st.merge(ly, on=["code6", "fy", "q"], how="left")
    st["q_yoy"] = np.where((st["q_np_ly"].notna()) & (st["q_np_ly"].abs() > 1e5),
                           (st["q_np"] - st["q_np_ly"]) / st["q_np_ly"].abs(), np.nan)
    st["yoy_l1"] = st.groupby("code6")["np_yoy"].shift(1)
    st["yoy_l2"] = st.groupby("code6")["np_yoy"].shift(2)
    st["qyoy_l1"] = st.groupby("code6")["q_yoy"].shift(1)
    st["trade_date"] = map_to_avail_td(st["raw_date"], cal)
    st = st.dropna(subset=["trade_date"]).copy()
    st = st[st["raw_date"] >= "2021-01-01"].copy()

    # E1b: loss-to-profit turnaround (YTD or single quarter)
    cond_turn = ((st["np"] > 0) & (st["np_ly"] < 0)) | ((st["q_np"] > 0) & (st["q_np_ly"] < 0))
    b1 = st[cond_turn].copy()
    if not b1.empty:
        s = (b1["np_yoy"].fillna(1.0) * 100.0).clip(0, 1000)
        rows.append(pd.DataFrame({
            "trade_date": b1["trade_date"], "code6": b1["code6"],
            "archetype": "E1_NP_TURNAROUND", "sub_type": "E1b_STMT_TURN",
            "strength": s.astype(float), "source": "three_statements",
            "detail": "rpt=" + b1["rpt_dt"].dt.strftime("%Y-%m-%d") + ";turn=L2P",
            "raw_date": b1["raw_date"],
        }))

    # E1c: consecutive >=2 quarters negative np_yoy snapping to >= +30% positive inflection
    cond_inflect = (st["yoy_l1"] < 0) & (st["yoy_l2"] < 0) & (st["np_yoy"] >= 0.30) & (st["np"] > 0)
    c1 = st[cond_inflect].copy()
    if not c1.empty:
        s = (c1["np_yoy"] * 100.0).clip(30, 1000)
        rows.append(pd.DataFrame({
            "trade_date": c1["trade_date"], "code6": c1["code6"],
            "archetype": "E1_NP_TURNAROUND", "sub_type": "E1c_STMT_DECL_INFLECT",
            "strength": s.astype(float), "source": "three_statements",
            "detail": "rpt=" + c1["rpt_dt"].dt.strftime("%Y-%m-%d") + ";yoy=" + s.round(1).astype(str),
            "raw_date": c1["raw_date"],
        }))

    # E2b: YTD np_yoy >= +50% and accelerating >= +30pp vs prior period
    cond_ay = (st["np"] > 0) & (st["np_yoy"] >= 0.50) & ((st["np_yoy"] - st["yoy_l1"]) >= 0.30)
    b2 = st[cond_ay].copy()
    if not b2.empty:
        s = (b2["np_yoy"] * 100.0).clip(50, 1000)
        rows.append(pd.DataFrame({
            "trade_date": b2["trade_date"], "code6": b2["code6"],
            "archetype": "E2_NP_SURGE_ACCEL", "sub_type": "E2b_STMT_ACCEL_YTD",
            "strength": s.astype(float), "source": "three_statements",
            "detail": "rpt=" + b2["rpt_dt"].dt.strftime("%Y-%m-%d") + ";ytd_yoy=" + s.round(1).astype(str),
            "raw_date": b2["raw_date"],
        }))

    # E2c: single-quarter q_yoy >= +50% and accelerating >= +30pp vs prior quarter
    cond_aq = (
        (st["q_np"] > 0) & (st["q_np_ly"] > 0)
        & (st["q_yoy"] >= 0.50) & ((st["q_yoy"] - st["qyoy_l1"]) >= 0.30)
    )
    c2 = st[cond_aq].copy()
    if not c2.empty:
        s = (c2["q_yoy"] * 100.0).clip(50, 1000)
        rows.append(pd.DataFrame({
            "trade_date": c2["trade_date"], "code6": c2["code6"],
            "archetype": "E2_NP_SURGE_ACCEL", "sub_type": "E2c_STMT_ACCEL_Q",
            "strength": s.astype(float), "source": "three_statements",
            "detail": "rpt=" + c2["rpt_dt"].dt.strftime("%Y-%m-%d") + ";q_yoy=" + s.round(1).astype(str),
            "raw_date": c2["raw_date"],
        }))

    out = pd.concat(rows, ignore_index=True)
    return dedup_cooldown(out, cal_map, cooldown_td=5)


_RE_BAD_COMMON = re.compile(
    r"法律意见书|核查意见|审计报告|评估报告|问询函|风险提示|独立意见|监事会|审议会议|"
    r"并购重组审核委员会|回复|答复|可行性研究报告|环评|募集资金存放|更换.{0,10}顾问|无法在规定时间"
)
_RE_TERM = re.compile(r"终止|取消|解除|放弃|撤回")
_RE_E3A = re.compile(r"控制权变更|实际控制人变更|实际控制人发生变更|控股权.{0,6}变更|协议转让.{0,12}控制")
_RE_E3B = re.compile(r"重大资产重组|发行股份购买|重大资产置换|收购.{0,24}股权|并购")
_RE_E4A = re.compile(r"定点|中标|重大合同|战略合作协议|框架协议|供货协议|进入.{0,12}供应链")
_RE_E4A_BAD = re.compile(r"关联交易|关连交易|租赁|采购框架协议|募集资金|日常关联|续签")
_RE_E5 = re.compile(
    r"投资建设|新建.{0,12}项目|扩产|二期.{0,8}扩|泰国.{0,12}基地|墨西哥.{0,12}基地|"
    r"柬埔寨.{0,12}基地|越南.{0,12}基地|马来西亚.{0,12}基地|海外.{0,10}生产基地|年产.{0,12}万"
)
_RE_E5_BAD = re.compile(r"变更用途|延期|结项|永久补充")
_RE_E6A = re.compile(r"董事长.{0,6}变更|选举.{0,8}董事长|聘任.{0,4}(?<!副)总经理|完成换届选举|换届选举")
_RE_E6B = re.compile(r"股权激励|员工持股")
_RE_E6B_KEEP = re.compile(r"草案|计划\(|计划的公告|首次授予")
_RE_E6B_BAD = re.compile(
    r"届满|展期|解除限售|解锁|归属|作废|注销|回购注销|调整|管理办法|修订稿|持有人会议|"
    r"实施考核|行权结果|非交易过户|激励对象名单|预留授予"
)
_RE_E6C = re.compile(r"回购股份|增持.{0,8}计划")
_RE_E6C_KEEP = re.compile(r"方案|提议|拟.{0,4}回购|首次回购|增持.{0,8}计划")
_RE_E6C_BAD = re.compile(
    r"进展|前十名|结果|实施完毕|届满|注销|减持|权益变动报告书|调整回购|变动报告|比例达到"
)
_RE_E7C = re.compile(r"量产|通过.{0,8}验证|小批量|新品推广|第二增长曲线|送样")
_RE_E7C_BAD = re.compile(r"种业|玉米|水稻|大豆|小麦|棉花|审定")


def extract_notices_events(cal: np.ndarray, cal_map: dict) -> tuple[pd.DataFrame, dict]:
    db_path = DATA_DIR / "cninfo_notices_5y_pit.db"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    sql = """
    SELECT sec_code, sec_name, title, ann_type, trade_date_avail
    FROM notices
    WHERE trade_date_avail >= '2021-01-04' AND trade_date_avail <= '2026-12-18'
      AND (
        title LIKE '%控制权%' OR title LIKE '%实际控制人%' OR title LIKE '%重大资产重组%'
        OR title LIKE '%发行股份购买%' OR title LIKE '%重大资产置换%' OR title LIKE '%收购%股权%' OR title LIKE '%并购%'
        OR title LIKE '%定点%' OR title LIKE '%中标%' OR title LIKE '%重大合同%'
        OR title LIKE '%战略合作%' OR title LIKE '%框架协议%' OR title LIKE '%供货协议%' OR title LIKE '%供应链%'
        OR title LIKE '%投资建设%' OR title LIKE '%新建%项目%' OR title LIKE '%扩产%'
        OR title LIKE '%生产基地%' OR title LIKE '%年产%万%'
        OR title LIKE '%董事长%' OR title LIKE '%总经理%' OR title LIKE '%换届%'
        OR title LIKE '%股权激励%' OR title LIKE '%员工持股%'
        OR title LIKE '%回购股份%' OR title LIKE '%增持%计划%'
        OR title LIKE '%量产%' OR title LIKE '%小批量%' OR title LIKE '%新品%' OR title LIKE '%送样%'
        OR title LIKE '%客户验证%' OR title LIKE '%第二增长曲线%'
      )
    """
    df = pd.read_sql(sql, con)
    cov = pd.read_sql(
        "SELECT substr(trade_date_avail,1,4) AS yr, "
        "COUNT(DISTINCT CASE WHEN ann_type NOT LIKE '%业绩预告%' THEN trade_date_avail END) AS non_yjyg_days, "
        "SUM(CASE WHEN ann_type NOT LIKE '%业绩预告%' THEN 1 ELSE 0 END) AS non_yjyg_rows "
        "FROM notices WHERE trade_date_avail >= '2021-01-04' GROUP BY yr ORDER BY yr",
        con,
    )
    con.close()

    df["code6"] = norm_code6(df["sec_code"])
    df = df[df["code6"].str.match(r"^(00|30|60|68)\d{4}$")].copy()
    df["trade_date"] = map_to_avail_td(df["trade_date_avail"], cal)
    df = df.dropna(subset=["trade_date"]).copy()
    titles = df["title"].astype(str).to_numpy()
    raw_d = df["trade_date_avail"].astype(str).str[:10].to_numpy()
    tds = df["trade_date"].to_numpy()
    codes = df["code6"].to_numpy()

    recs: list[tuple] = []
    for i in range(len(df)):
        t = titles[i]
        if _RE_BAD_COMMON.search(t) or t[:3] in ("1-1", "3-1", "3-2", "3-4"):
            continue
        is_term = bool(_RE_TERM.search(t))
        if not is_term:
            if _RE_E3A.search(t):
                recs.append((tds[i], codes[i], "E3_CONTROL_MA", "E3a_CONTROL_CHANGE", 2.0, "cninfo_notice", t[:80], raw_d[i]))
            elif _RE_E3B.search(t):
                recs.append((tds[i], codes[i], "E3_CONTROL_MA", "E3b_MA_ACQ", 1.0, "cninfo_notice", t[:80], raw_d[i]))
            if _RE_E4A.search(t) and not _RE_E4A_BAD.search(t):
                # Guard against company name containing "供应链"
                t_body = t.split(":", 1)[1] if ":" in t else t
                if _RE_E4A.search(t_body):
                    sc = 2.0 if ("定点" in t_body or "重大合同" in t_body) else 1.0
                    recs.append((tds[i], codes[i], "E4_CONTRACT_CUST", "E4a_CONTRACT_NOTICE", sc, "cninfo_notice", t[:80], raw_d[i]))
            if _RE_E5.search(t) and not _RE_E5_BAD.search(t):
                sc = 2.0 if any(k in t for k in ("泰国", "墨西哥", "柬埔寨", "越南", "马来西亚", "海外")) else 1.0
                recs.append((tds[i], codes[i], "E5_CAPEX_EXPAND", "E5_CAPEX_EXPAND", sc, "cninfo_notice", t[:80], raw_d[i]))
            if _RE_E6B.search(t) and _RE_E6B_KEEP.search(t) and not _RE_E6B_BAD.search(t):
                recs.append((tds[i], codes[i], "E6_GOV_INCENTIVE", "E6b_INCENTIVE", 1.0, "cninfo_notice", t[:80], raw_d[i]))
            if _RE_E6C.search(t) and _RE_E6C_KEEP.search(t) and not _RE_E6C_BAD.search(t):
                sc = 2.0 if "增持" in t else 1.0
                recs.append((tds[i], codes[i], "E6_GOV_INCENTIVE", "E6c_BUYBACK", sc, "cninfo_notice", t[:80], raw_d[i]))
            if _RE_E7C.search(t) and not _RE_E7C_BAD.search(t):
                recs.append((tds[i], codes[i], "E7_TAM_SHIFT", "E7c_NOTICE_NEW_PROD", 2.0, "cninfo_notice", t[:80], raw_d[i]))
        if _RE_E6A.search(t) and not is_term:
            sc = 2.0 if ("董事长" in t and "变更" in t) or "换届" in t else 1.0
            recs.append((tds[i], codes[i], "E6_GOV_INCENTIVE", "E6a_MGMT_CHANGE", sc, "cninfo_notice", t[:80], raw_d[i]))

    out = pd.DataFrame(recs, columns=pd.Index(["trade_date", "code6", "archetype", "sub_type", "strength", "source", "detail", "raw_date"]))
    parts = []
    cd_map = {
        "E3a_CONTROL_CHANGE": 60, "E3b_MA_ACQ": 60, "E4a_CONTRACT_NOTICE": 30,
        "E5_CAPEX_EXPAND": 60, "E6a_MGMT_CHANGE": 90, "E6b_INCENTIVE": 90,
        "E6c_BUYBACK": 60, "E7c_NOTICE_NEW_PROD": 45,
    }
    for sub, g in out.groupby("sub_type"):
        parts.append(dedup_cooldown(g, cal_map, cd_map.get(str(sub), 30)))
    res = pd.concat(parts, ignore_index=True) if parts else out
    return res, {"notice_coverage_by_year": cov.to_dict("records")}


_RE_IR_E4B = re.compile(
    r"(获得|取得|拿到|斩获|新增).{0,10}(定点|中标|重大合同|大单)|"
    r"(进入|切入).{0,10}(供应链|供应体系|客户名单)|"
    r"导入.{0,10}(头部|国际|北美|海外|核心|知名|Tier\s*1|T1|一线)|"
    r"(通过|完成).{0,8}(客户认证|客户验证|审厂|供应商准入)|"
    r"(已实现|开始|正式).{0,6}批量供货"
)
_RE_IR_E7B = re.compile(
    r"(新产品|新品|新一代|第二代|第三代).{0,12}(量产|小批量|出货|交付|放量)|"
    r"第二增长曲线|切入.{0,12}(新赛道|赛道)|"
    r"送样.{0,10}(通过|验证|测试|客户)|小批量(交付|供货|出货)|首发新品"
)


def extract_ir_qa_events(cal: np.ndarray, cal_map: dict) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_ir_qa_5y_pit.db'}?mode=ro", uri=True)
    df = pd.read_sql(
        "SELECT sec_code, trade_date_avail, title, full_text FROM ir_qa "
        "WHERE trade_date_avail >= '2021-01-04' AND trade_date_avail <= '2026-12-18'",
        con,
    )
    con.close()
    df["code6"] = norm_code6(df["sec_code"])
    df = df[df["code6"].str.match(r"^(00|30|60|68)\d{4}$")].copy()
    df["trade_date"] = map_to_avail_td(df["trade_date_avail"], cal)
    df = df.dropna(subset=["trade_date"]).copy()
    texts = df["full_text"].fillna("").astype(str).to_numpy()
    tds = df["trade_date"].to_numpy()
    codes = df["code6"].to_numpy()
    raw_d = df["trade_date_avail"].astype(str).str[:10].to_numpy()

    recs: list[tuple] = []
    for i in range(len(df)):
        tx = texts[i]
        m4 = _RE_IR_E4B.findall(tx)
        if m4:
            sc = float(min(len(m4), 5))
            hit = _RE_IR_E4B.search(tx)
            snip = tx[max(0, hit.start() - 6):hit.end() + 14].replace("\n", " ")[:48] if hit else "ir_contract"
            recs.append((tds[i], codes[i], "E4_CONTRACT_CUST", "E4b_CONTRACT_IR_QA", sc, "cninfo_ir_qa", snip, raw_d[i]))
        m7 = _RE_IR_E7B.findall(tx)
        if m7:
            sc = float(min(len(m7), 5))
            hit = _RE_IR_E7B.search(tx)
            snip = tx[max(0, hit.start() - 6):hit.end() + 14].replace("\n", " ")[:48] if hit else "ir_newprod"
            recs.append((tds[i], codes[i], "E7_TAM_SHIFT", "E7b_IR_NEW_PROD", sc, "cninfo_ir_qa", snip, raw_d[i]))

    out = pd.DataFrame(recs, columns=pd.Index(["trade_date", "code6", "archetype", "sub_type", "strength", "source", "detail", "raw_date"]))
    parts = [dedup_cooldown(g, cal_map, 45) for _, g in out.groupby("sub_type")]
    return pd.concat(parts, ignore_index=True) if parts else out


def extract_mainline_e7a(cal: np.ndarray, cal_map: dict) -> pd.DataFrame:
    cols = ["as_of_date", "code6", "l1_id", "l1_name", "l2_id", "shift_vs_3m", "chain_score"]
    ml = pd.read_parquet(DATA_DIR / "mainline_master" / "all_a_mainline_pit_5y.parquet", columns=cols)
    ml["code6"] = norm_code6(ml["code6"])
    ml = ml[ml["code6"].str.match(r"^(00|30|60|68)\d{4}$")].copy()
    ml = ml.sort_values(["code6", "as_of_date"]).reset_index(drop=True)
    ml["prev_l1"] = ml.groupby("code6")["l1_id"].shift(1)
    ml["prev_chain"] = ml.groupby("code6")["chain_score"].shift(1)
    # Hot L1 shift: strong 3m score jump >= 25 OR switched L1 with chain_score jump >= 15 and >= 30
    cond_shift = (ml["shift_vs_3m"] >= 25.0) | (
        ml["prev_l1"].notna()
        & (ml["l1_id"] != ml["prev_l1"])
        & (ml["chain_score"] >= 30.0)
        & ((ml["chain_score"] - ml["prev_chain"].fillna(0.0)) >= 15.0)
    )
    e7 = ml[cond_shift].copy()
    e7["raw_date"] = e7["as_of_date"].astype(str).str[:10]
    e7["trade_date"] = map_to_avail_td(e7["raw_date"], cal)
    e7 = e7.dropna(subset=["trade_date"]).copy()
    strength = np.maximum(e7["shift_vs_3m"].fillna(0.0), (e7["chain_score"] - e7["prev_chain"].fillna(0.0)).fillna(0.0))
    out = pd.DataFrame({
        "trade_date": e7["trade_date"], "code6": e7["code6"],
        "archetype": "E7_TAM_SHIFT", "sub_type": "E7a_MAINLINE_SHIFT",
        "strength": strength.clip(0, 100).astype(float), "source": "mainline_pit",
        "detail": "l1=" + e7["l1_id"].astype(str) + ";sh3m=" + e7["shift_vs_3m"].fillna(0).round(1).astype(str),
        "raw_date": e7["raw_date"],
    })
    return dedup_cooldown(out, cal_map, cooldown_td=40)


def extract_broker_e8(cal: np.ndarray, cal_map: dict) -> pd.DataFrame:
    cols = ["publish_date", "code", "org_code", "is_first_coverage", "rating_change_label", "title"]
    br = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=cols)
    br["code6"] = norm_code6(br["code"])
    br = br[br["code6"].str.match(r"^(00|30|60|68)\d{4}$")].copy()
    br["raw_date"] = br["publish_date"].astype(str).str[:10]
    br["trade_date"] = map_to_avail_td(br["raw_date"], cal)
    br = br.dropna(subset=["trade_date"]).copy()
    br["td_idx"] = br["trade_date"].map(cal_map).astype(np.int32)
    br["org_code"] = br["org_code"].astype(str)
    br = br.sort_values(["code6", "td_idx", "org_code"]).reset_index(drop=True)

    rows: list[pd.DataFrame] = []
    # E8a: first coverage (and mark quiet-period >= 120td since any prior broker report!)
    prev_td = br.groupby("code6")["td_idx"].shift(1)
    br["quiet_gap"] = np.where(
        prev_td.notna(),
        br["td_idx"] - prev_td,
        np.where(br["td_idx"] >= 120, br["td_idx"], np.nan),
    )
    fc = br[br["is_first_coverage"].fillna(False).astype(bool)].copy()
    if not fc.empty:
        fc_d = fc.sort_values(["code6", "trade_date", "quiet_gap"], ascending=[True, True, False]).drop_duplicates(["code6", "trade_date"])
        rows.append(pd.DataFrame({
            "trade_date": fc_d["trade_date"], "code6": fc_d["code6"],
            "archetype": "E8_FIRST_COV_SURGE", "sub_type": "E8a_FIRST_COV",
            "strength": np.where(fc_d["quiet_gap"] >= 120, 2.0, 1.0),
            "source": "broker_reports",
            "detail": "qgap=" + fc_d["quiet_gap"].fillna(-1).clip(-1, 999).astype(int).astype(str),
            "raw_date": fc_d["raw_date"],
        }))
        fcq = fc_d[fc_d["quiet_gap"] >= 120].copy()
        if not fcq.empty:
            rows.append(pd.DataFrame({
                "trade_date": fcq["trade_date"], "code6": fcq["code6"],
                "archetype": "E8_FIRST_COV_SURGE", "sub_type": "E8a_FIRST_COV_QUIET",
                "strength": 2.0, "source": "broker_reports",
                "detail": "quiet>=120td;gap=" + fcq["quiet_gap"].fillna(-1).clip(-1, 999).astype(int).astype(str),
                "raw_date": fcq["raw_date"],
            }))

    # E8b: >= 3 distinct brokers within 15 trading days after >= 120 quiet trading days
    br_org_day = br.drop_duplicates(["code6", "td_idx", "org_code"])
    recs: list[tuple] = []
    for code6, g in br_org_day.groupby("code6", sort=False):
        idxs = g["td_idx"].to_numpy()
        orgs = g["org_code"].to_numpy()
        tds = g["trade_date"].to_numpy()
        raws = g["raw_date"].to_numpy()
        n = len(idxs)
        last_trig = -10**9
        for i in range(n):
            if idxs[i] - last_trig < 60:
                continue
            # Check quiet period before the start of this 15td burst
            win_start = idxs[i] - 15
            # First report in [win_start, idxs[i]]
            j = i
            while j > 0 and idxs[j - 1] >= win_start:
                j -= 1
            prior_gap = idxs[j] - idxs[j - 1] if j > 0 else (idxs[j] if idxs[j] >= 120 else -1)
            if prior_gap >= 120:
                n_orgs = len(set(orgs[j:i + 1]))
                if n_orgs >= 3:
                    recs.append((tds[i], code6, "E8_FIRST_COV_SURGE", "E8b_COV_SURGE", float(n_orgs), "broker_reports", f"n_org={n_orgs};gap={int(prior_gap)}", raws[i]))
                    last_trig = idxs[i]
    if recs:
        rows.append(pd.DataFrame(recs, columns=pd.Index(["trade_date", "code6", "archetype", "sub_type", "strength", "source", "detail", "raw_date"])))

    out = pd.concat(rows, ignore_index=True)
    parts = [dedup_cooldown(g, cal_map, 20 if "FIRST_COV" in str(sub) else 60) for sub, g in out.groupby("sub_type")]
    return pd.concat(parts, ignore_index=True)


def build_flags_table(events: pd.DataFrame, cal: np.ndarray, cal_map: dict) -> pd.DataFrame:
    archs = [f"E{i}" for i in range(1, 9)]
    ev = events[["trade_date", "code6", "archetype"]].drop_duplicates().copy()
    ev["e_num"] = ev["archetype"].str.slice(0, 2)
    ev = ev[ev["e_num"].isin(archs)].copy()
    ev["td_idx"] = ev["trade_date"].map(cal_map).astype(np.int32)
    # Build sparse active lookup: for every event (td_idx, code6, e_num), mark [td_idx, td_idx+59]
    n_td = len(cal)
    records = []
    for code6, g in ev.groupby("code6", sort=False):
        t_idxs = g["td_idx"].to_numpy()
        e_nums = g["e_num"].to_numpy()
        # Bitmasks on active range
        m30: dict[int, int] = {}
        m60: dict[int, int] = {}
        for t, en in zip(t_idxs, e_nums):
            bit = 1 << (int(en[1]) - 1)
            hi30 = min(n_td, t + 30)
            hi60 = min(n_td, t + 60)
            for k in range(t, hi30):
                m30[k] = m30.get(k, 0) | bit
            for k in range(t, hi60):
                m60[k] = m60.get(k, 0) | bit
        for k in sorted(m60):
            records.append((k, code6, m30.get(k, 0), m60[k]))
    fl = pd.DataFrame(records, columns=pd.Index(["td_idx", "code6", "mask_30d", "mask_60d"]))
    fl["trade_date"] = cal[fl["td_idx"].to_numpy()]
    fl["mask_30d"] = fl["mask_30d"].astype(np.uint8)
    fl["mask_60d"] = fl["mask_60d"].astype(np.uint8)
    for i in range(1, 9):
        bit = 1 << (i - 1)
        fl[f"e{i}_30d"] = ((fl["mask_30d"] & bit) > 0).astype(np.int8)
        fl[f"e{i}_60d"] = ((fl["mask_60d"] & bit) > 0).astype(np.int8)
    return fl[["trade_date", "code6"] + [f"e{i}_30d" for i in range(1, 9)] + [f"e{i}_60d" for i in range(1, 9)]].sort_values(["trade_date", "code6"]).reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = load_trading_calendar()
    cal_map = {pd.Timestamp(d): i for i, d in enumerate(cal)}
    e12 = extract_e1_e2(cal, cal_map)
    enot, notice_audit = extract_notices_events(cal, cal_map)
    eir = extract_ir_qa_events(cal, cal_map)
    e7a = extract_mainline_e7a(cal, cal_map)
    e8 = extract_broker_e8(cal, cal_map)

    events = pd.concat([e12, enot, eir, e7a, e8], ignore_index=True)
    events["trade_date"] = pd.to_datetime(events["trade_date"])
    events = events.sort_values(["trade_date", "code6", "archetype", "sub_type"]).reset_index(drop=True)
    events.to_parquet(EVENTS_PATH, index=False)

    flags = build_flags_table(events, cal, cal_map)
    flags.to_parquet(FLAGS_PATH, index=False)

    events["yr"] = events["trade_date"].dt.year.astype(str)
    audit = {
        "total_events": int(len(events)),
        "flags_rows": int(len(flags)),
        "date_range": [str(events["trade_date"].min().date()), str(events["trade_date"].max().date())],
        "by_archetype": events["archetype"].value_counts().sort_index().to_dict(),
        "by_sub_type_year": events.groupby(["sub_type", "yr"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "notice_audit": notice_audit,
    }
    AUDIT_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED events={len(events)} flags={len(flags)}")
    print(events.groupby(["archetype", "yr"]).size().unstack(fill_value=0).to_string())
    print("\n--- sub_type x year ---")
    print(events.groupby(["sub_type", "yr"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
