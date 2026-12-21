#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_extract_pit_events.py — Extract strictly PIT E1..E4 events (2024-06..2026-12) for 221-pool stocks."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w4_cross_backtest"
OUT_DIR.mkdir(parents=True, exist_ok=True)

L3_JSON = DATA_DIR / "mainline_master/l3_core_pools_latest.json"
SFC_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"
FLASH_DELTA_PQ = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet"
EARNINGS_PQ = DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet"

# Regexes for E1..E4 event classification (zero traditional financial ratios!)
RE_E1_GOV = re.compile(
    r"(?:实际控制人变更|实控人变更|控制权变更|控股股东变更|选举.*董事长|聘任.*董事长|新任董事长|"
    r"聘任.*(?:总裁|总经理)|董事长变更|总经理变更|撤销退市风险警示|摘帽|重整计划|司法重整|破产重整|债务重组)"
)
RE_E1_INC = re.compile(
    r"(?:股权激励(?:计划|草案)|限制性股票激励|股票期权激励|回购(?:公司)?(?:部分)?(?:A股|社会公众)?股份(?:方案|预案|报告书)|"
    r"控股股东增持|实际控制人增持|董监高增持|增持公司股份计划)"
)
RE_E1_NEG = re.compile(r"(?:终止|取消|放弃|失败|解除|失效|未通过|进展.*结束|实施结果|实施完毕|届满|减持)")

RE_E2_TAM = re.compile(
    r"(?:重大合同|日常经营合同|中标通知书|中标候选人|项目中标|签订.*(?:框架协议|采购合同|供货协议|战略合作)|"
    r"定点通知|定点函|项目定点|进入.*供应链|批量供货|量产供货|送样通过|认证通过|验证通过|"
    r"新产线.*投产|项目.*投产|建成投产|扩产项目|新建产能|设立.*子公司|投资设立.*(?:科技|智能|新材料|半导体|机器人|算力))"
)
RE_E2_NEG = re.compile(r"(?:解除|终止|担保|授信|借款|银行|理财|募集资金|变更募集|未中标|落选|澄清|未涉及|暂未)")

RE_E3_TURN = re.compile(r"(?:扭亏为盈|实现扭亏|预计.*扭亏)")
RE_E3_AMP = re.compile(r"(?:净利润|归母净利润|扣非净利润).*?(?:预增|增长|同比增长|上升|变动).*?(\d+(?:\.\d+)?)\s*%")
RE_E3_NEG = re.compile(r"(?:预减|略减|首亏|续亏|增亏|下降|下滑|亏损|业绩修正.*下)")

RE_E4_MA = re.compile(
    r"(?:发行股份购买资产|重大资产重组|资产重组预案|重大资产购买|并购重组|"
    r"筹划(?:收购|购买|重组)|拟收购.*(?:股权|股份|资产)|现金收购.*(?:股权|股份|资产)|跨界收购|资产注入|收购控股权)"
)
RE_E4_NEG = re.compile(
    r"(?:解除限售|限售股份|解禁|减值测试|业绩承诺|核查意见|独立意见|法律意见|评估报告|审计报告|"
    r"终止|取消|撤回|出售.*股权|转让.*股权|放弃优先)"
)

RE_BROKER_NOISE = re.compile(r"(?:维持.{0,6}评级|目标价|研报|我们认为|建议关注|行业.*展望|盘中|涨停|跌停|封板|连板|龙虎榜)")


def load_221_universe() -> tuple[list[str], dict[str, list[str]], pd.DataFrame]:
    raw = json.loads(L3_JSON.read_text(encoding="utf-8"))
    codes: set[str] = set()
    code_to_names: dict[str, list[str]] = {}
    for _, arr in raw["l1_segments"].items():
        for it in arr:
            for c in it["codes"]:
                codes.add(str(c).zfill(6))
    code_list = sorted(codes)
    sfc_names = ds.dataset(SFC_PQ, format="parquet").scanner(
        columns=["code6", "name"],
        filter=(ds.field("date") >= "2024-06-01") & (ds.field("code6").isin(code_list)),
    ).to_table().to_pandas().drop_duplicates()
    for r in sfc_names.itertuples(index=False):
        nm = re.sub(r"^(?:XD|XR|DR|\*?ST|ST)", "", str(r.name).replace("Ａ", "A")).strip()
        if len(nm) >= 2:
            code_to_names.setdefault(r.code6, [])
            if nm not in code_to_names[r.code6]:
                code_to_names[r.code6].append(nm)
    cal_df = ds.dataset(SFC_PQ, format="parquet").scanner(
        columns=["date"], filter=ds.field("date") >= "2024-06-01"
    ).to_table().to_pandas().drop_duplicates().sort_values("date")
    return code_list, code_to_names, cal_df


def _next_trade_date(cal: list[str], dt_str: str) -> str:
    import bisect
    pos = bisect.bisect_right(cal, dt_str[:10])
    return cal[pos] if pos < len(cal) else dt_str[:10]


def classify_text_events(title: str, ann_type: str = "") -> list[tuple[str, str]]:
    """Return list of (event_type, sub_tag) matched by title/ann_type."""
    out: list[tuple[str, str]] = []
    t = str(title or "")
    at = str(ann_type or "")

    # E1: turnaround / governance / incentive / buyback
    if not RE_E1_NEG.search(t):
        if at in ("股东/实际控制人变更", "撤销退市风险警示", "债务重组") or RE_E1_GOV.search(t):
            out.append(("E1", "E1_gov_turn"))
        elif at in ("股权激励计划", "股权激励计划摘要", "回购预案", "回购报告书", "股东/实际控制人股份增持") or RE_E1_INC.search(t):
            out.append(("E1", "E1_inc_buyback"))

    # E2: TAM expansion / big customer / new capacity / contract
    if not RE_E2_NEG.search(t):
        if at == "重大合同" or RE_E2_TAM.search(t):
            sub = "E2_nomination_cust" if re.search(r"定点|供应链|批量|送样|认证|验证", t) else "E2_contract_cap"
            out.append(("E2", sub))

    # E3: net profit inflection (turn profit / >=50% / >=100%)
    if not RE_E3_NEG.search(t):
        if at == "业绩预告:扭亏" or RE_E3_TURN.search(t):
            out.append(("E3", "E3_turn_profit"))
        elif at == "业绩预告:预增" or at == "业绩快报" or "业绩预告" in t or "业绩快报" in t or "净利润" in t:
            m = RE_E3_AMP.search(t)
            if m:
                amp = float(m.group(1))
                if amp >= 100.0:
                    out.append(("E3", "E3_yuzeng100"))
                elif amp >= 50.0:
                    out.append(("E3", "E3_yuzeng50"))
            elif at == "业绩预告:预增":
                out.append(("E3", "E3_yuzeng50"))

    # E4: M&A / restructuring / asset injection
    if not RE_E4_NEG.search(t):
        if ("并购重组" in at and ("报告书" in at or "问询" in at or "委会议" in at)) or RE_E4_MA.search(t):
            out.append(("E4", "E4_ma_restruct"))
        elif at == "收购出售资产/股权" and ("收购" in t or "购买" in t or "注入" in t):
            out.append(("E4", "E4_ma_acq"))
    return out


def extract_cninfo_events(codes: list[str]) -> list[dict[str, Any]]:
    p = os.path.realpath(CNINFO_DB)
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    ph = ",".join("?" * len(codes))
    sql = (
        f"SELECT sec_code, title, ann_type, pub_datetime_cst, trade_date_avail "
        f"FROM notices WHERE pub_datetime_cst >= '2024-06-01' AND sec_code IN ({ph})"
    )
    recs: list[dict[str, Any]] = []
    for c6, title, ann_type, pdt, tda in con.execute(sql, codes):
        if "每股收益" in str(title):
            continue
        matched = classify_text_events(title, ann_type)
        for etype, sub_tag in matched:
            recs.append({
                "code6": str(c6).zfill(6),
                "pub_date": str(pdt)[:10],
                "pub_datetime_cst": str(pdt)[:19],
                "trade_date_avail": str(tda)[:10],
                "event_type": etype,
                "sub_tag": sub_tag,
                "source": "cninfo",
                "title_short": str(title)[:90],
            })
    con.close()
    return recs


def extract_earnings_events(codes_set: set[str], cal: list[str]) -> list[dict[str, Any]]:
    ep = pd.read_parquet(
        EARNINGS_PQ,
        columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "notice_date_imputed", "PREDICT_CONTENT"],
    )
    ep["c6"] = ep["SECURITY_CODE"].astype(str).str.zfill(6)
    ep["nd"] = ep["NOTICE_DATE"].astype(str).str[:10]
    ep = ep[(ep["nd"] >= "2024-06-01") & (ep["notice_date_imputed"] == 0) & (ep["c6"].isin(codes_set))]
    recs: list[dict[str, Any]] = []
    for r in ep.itertuples(index=False):
        pt = str(r.PREDICT_TYPE or "")
        lo = float(r.ADD_AMP_LOWER) if pd.notna(r.ADD_AMP_LOWER) else None
        hi = float(r.ADD_AMP_UPPER) if pd.notna(r.ADD_AMP_UPPER) else None
        amp = hi if (lo is None and hi is not None) else (lo if hi is None else ((lo + hi) / 2.0 if lo is not None else None))
        sub = None
        if pt == "扭亏":
            sub = "E3_turn_profit"
        elif pt in ("预增", "略增", "减亏") and amp is not None:
            if amp >= 100.0:
                sub = "E3_yuzeng100"
            elif amp >= 50.0:
                sub = "E3_yuzeng50"
        elif pt == "预增":
            sub = "E3_yuzeng50"
        if sub is None:
            continue
        tda = _next_trade_date(cal, r.nd)
        recs.append({
            "code6": r.c6,
            "pub_date": r.nd,
            "pub_datetime_cst": r.nd + " 00:00:00",
            "trade_date_avail": tda,
            "event_type": "E3",
            "sub_tag": sub,
            "source": "earnings_pq",
            "title_short": f"[{pt}] {str(r.PREDICT_CONTENT or '')[:75]}",
        })
    return recs


def extract_flash_events(codes_set: set[str], code_to_names: dict[str, list[str]], cal: list[str]) -> list[dict[str, Any]]:
    name_map_multi: dict[str, set[str]] = {}
    for c6, nms in code_to_names.items():
        for nm in nms:
            name_map_multi.setdefault(nm, set()).add(c6)
    name_to_code = {nm: next(iter(s)) for nm, s in name_map_multi.items() if len(s) == 1}
    rx_head = re.compile(r"^(?:【[^】]{1,14}】)?\s*([\u4e00-\u9fffA-Za-z0-9\*]{2,10}?)(?:[(（]([036]\d{5})[)）])?\s*[:：](.+)$")

    def _scan_iter(rows_iter) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pdt, title, content in rows_iter:
            txt = " ".join(str(title or content or "").split())
            if len(txt) < 12 or RE_BROKER_NOISE.search(txt):
                continue
            m = rx_head.match(txt)
            if not m:
                continue
            nm, c6_grp, body = m.group(1), m.group(2), m.group(3)
            c6 = c6_grp if (c6_grp in codes_set) else name_to_code.get(nm)
            if not c6:
                continue
            if "证券" in nm and not re.search(r"回购|股权激励|收购|重组|实控人|董事长|业绩预告|业绩快报|扭亏", body):
                continue
            matched = classify_text_events(body, "")
            if not matched:
                continue
            pdt_s = str(pdt)[:19]
            pdate = pdt_s[:10]
            # Strict intraday/after-hours cutoff: >= 15:00 available next trading day; < 09:30 available same trading day
            tda = _next_trade_date(cal, pdate) if (pdt_s[11:19] >= "15:00:00" or pdate not in set(cal)) else pdate
            for etype, sub_tag in matched:
                out.append({
                    "code6": c6, "pub_date": pdate, "pub_datetime_cst": pdt_s,
                    "trade_date_avail": tda, "event_type": etype, "sub_tag": sub_tag,
                    "source": "flash_news", "title_short": txt[:90],
                })
        return out

    recs: list[dict[str, Any]] = []
    p = os.path.realpath(FLASH_DB)
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    cur = con.execute("SELECT pub_datetime_cst, title, content FROM flash_news WHERE pub_datetime_cst >= '2024-06-01'")
    recs.extend(_scan_iter(cur))
    con.close()

    if FLASH_DELTA_PQ.exists():
        fdf = pd.read_parquet(FLASH_DELTA_PQ, columns=["pub_datetime_cst", "title", "content"])
        fdf = fdf[fdf["pub_datetime_cst"].astype(str) >= "2026-11-11 21:49:06"]
        recs.extend(_scan_iter(zip(fdf["pub_datetime_cst"], fdf["title"], fdf["content"])))
    return recs


def main() -> None:
    t0 = time.time()
    codes, code_to_names, cal_df = load_221_universe()
    codes_set = set(codes)
    cal = cal_df["date"].astype(str).tolist()
    print(f"[Step1] Universe={len(codes)} codes, cal={cal[0]}..{cal[-1]} ({len(cal)} days)", flush=True)

    r_cn = extract_cninfo_events(codes)
    print(f"[Step1] cninfo events: {len(r_cn)}", flush=True)
    r_ep = extract_earnings_events(codes_set, cal)
    print(f"[Step1] earnings_pq events: {len(r_ep)}", flush=True)
    r_fl = extract_flash_events(codes_set, code_to_names, cal)
    print(f"[Step1] flash_news events: {len(r_fl)}", flush=True)

    df = pd.DataFrame(r_cn + r_ep + r_fl)
    df = df.sort_values(["code6", "pub_date", "event_type", "sub_tag", "source"]).drop_duplicates(
        subset=["code6", "pub_date", "event_type", "sub_tag"], keep="first"
    ).reset_index(drop=True)

    out_pq = OUT_DIR / "pit_events_221.parquet"
    df.to_parquet(out_pq, index=False)

    audit = {
        "total_events": int(len(df)),
        "unique_codes_hit": int(df["code6"].nunique()),
        "by_event_type": df["event_type"].value_counts().to_dict(),
        "by_sub_tag": df["sub_tag"].value_counts().to_dict(),
        "by_source": df["source"].value_counts().to_dict(),
        "by_quarter": df["pub_date"].str[:7].value_counts().sort_index().to_dict(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "step1_event_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step1 DONE in {audit['elapsed_sec']}s] total={len(df)}, codes={df['code6'].nunique()}, by_type={audit['by_event_type']}", flush=True)


if __name__ == "__main__":
    main()
