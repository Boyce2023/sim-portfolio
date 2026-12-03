#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_feat_name_consensus.py — Strictly PIT Stock Name Genes & Cross-Strategy Consensus Factors.
Build 56 strictly PIT factors (<= date, <= end_cutoff) combining:
  - Group A (28): Cross-strategy 8-strategy verified scoring genes (V16 pure outsider, pioneer word,
    high-dragon lockup/real-FMV, price tiers, TECH_RE, HARD_TECH_RE, EVENT_BASKET, 1to2 morning
    hard-turnover, seal_amt_ratio, CNINFO IR surveys, LHB top youzi / day surfer / quant / inst,
    early-seal 09:35, LHB net buy, top-youzi locked, turn-boards count,
    exchange 5d regulatory pressure, old-face plate continuity).
  - Group B (28): Strictly PIT Stock Name & Identity Recognition Genes (using ONLY historical
    date-stamped PIT names <= date, zero current-name backfill leakage!): name-hits-theme/reason,
    hard-tech/mfg/traditional/SOE/regional/auspicious/zodiac/number roots, name length,
    code board prefixes (000/002/600/603/601), code digit patterns, and 1Y/2Y old-monster memory.
Zero yfinance (D12). All SQLite strictly mode=ro. Full `end_cutoff` physical truncation support.
"""
from __future__ import annotations

import bisect
import glob
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"

KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"
ZT_TAPE_DB = DATA / "zt_micro_tape_5y_pit.db"
THS_YOUZI_PARQ = DATA / "ths_pit_youzi_5y.parquet"
BROKER_PARQ = DATA / "a_broker_reports_5y_pit.parquet"
IR_QA_DB = DATA / "cninfo_ir_qa_5y_pit.db"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"
CLEAN_LHB_PARQ = DATA / "clean_lhb_5y.parquet"
CSRC_PIT_CSV = DATA / "csrc_industry_pit_clean.csv"
CSRC_L2_CSV = DATA / "csrc_industry_l2.csv"
ZT_POOL_DIR = DATA / "zt_pool"
THS_LU_DIR = DATA / "ths_limit_up_daily"

# Cross-strategy regexes (exact parity with fast_1to2 / fast_2to3 / fast_high_dragon / fast_3to4)
HARD_TECH_RE = re.compile(
    r"(?:机器人|减速器|工业母机|芯片|半导体|光通信|算力|人工智能|AI|软件|信创|华为|消费电子|PCB|通信|数据|数字|智能驾驶|无人驾驶)"
)
TECH_HD_RE = re.compile(r"(?:算力|芯片|半导体|机器人|人工智能|AI|华为|低空|固态电池)")
EVENT_BASKET_SET = {
    "并购重组", "股权转让", "资产注入", "国企改革", "央企改革",
    "地方国资改革", "业绩增长", "预盈预增", "摘帽", "回购",
    "增持", "次新股", "高送转", "参股新股", "三季报增长",
    "半年报增长", "年报增长", "一季报增长", "中报增长",
}
CSRC_PURE_OUTSIDER = {
    "A01", "A02", "A03", "A04", "A05",
    "D44", "D45", "D46",
    "E47", "E48", "E49", "E50",
    "F51", "F52",
    "G53", "G54", "G55", "G56", "G58", "G59",
    "H61", "H62",
    "K70", "L72", "N77", "N78",
    "C13", "C14", "C15", "C17", "C18", "C19", "C20", "C21", "C22",
}
MA_PAT = re.compile(r"(重组|收购|股权转让|实控人变更|控制权变更|资产注入|借壳|控股|整合|中标|重大合同)")
HARD_NOTICE_PAT = re.compile(r"(重组|收购|股权转让|控制权|实控人变更|资产注入|借壳|重大合同|中标|战略合作|框架协议|投资设立)")
BAD_NOTICE_PAT = re.compile(r"(减持|问询函|监管函|警示函|立案|风险提示|业绩预亏|亏损|计提资产减值|退市风险|终止上市|违规|质押|冻结)")
REG_INC_RE = re.compile(r"(?:监管工作函|监管函|关注函|重点监控|停牌核查|问询函|警示函)")
REG_EXC_RE = re.compile(r"(?:回复|回函|核查意见|延期的|不涉及|取消|撤销|解除|不予)")
IR_SURVEY_RE = re.compile(r"(?:调研|投资者关系活动)")
PIONEER_TERM_RE = re.compile(r"[\u4e00-\u9fa5A-Za-z0-9]{2,8}(?:技术|材料|产品|装备|芯片|器件|电池|系统|模块|平台|光模块|算法|模型|协议)")

RE_TOP_YOUZI = re.compile(
    r"(?:大连金马路|大连黄河路|六一中路|天津东丽开发区二纬路|北京东直门南大街|北京广渠门内大街|"
    r"上海江苏路|上海建国西路|杭州延安路|兴业证券.*陕西分公司|西安朱雀大街|"
    r"南京太平南路|宁波桑田路|上海宛平南路|上海红宝石路|上海茅台路|宁波和源路|北京长椿街)"
)
RE_DAY_SURF_V41 = re.compile(
    r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|国泰.*宜昌|佛山绿景路|佛山季华六路|佛山季华五路|"
    r"佛山.*路|江阴.*营业部|东吴证券.*苏州|华泰证券.*苏州|国盛.*苏南|苏南分公司|开源.*西安西大街)"
)
RE_QUANT_HD = re.compile(r"(?:华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰(?:君安|海通).*总部|摩根大通)")
RE_LHASA = re.compile(r"(?:拉萨|东方财富证券.*拉萨)")
RE_INST = re.compile(r"机构专用")

# Stock Name Root Regexes
RE_NAME_HARD_TECH = re.compile(r"(?:科技|智能|电子|芯|微|光|通|数|信|软|算|网|云|机|精|电|能|航|军|药|生物|新材|半导体|激光|传感)")
RE_NAME_TECH_NARROW = re.compile(r"(?:科技|智能|电子|芯|微|光|通|数|信|软|算|网|云)")
RE_NAME_MFG_ENERGY = re.compile(r"(?:机|精|电|能|航|军|工|控|装备|重工|动力|新材|材料|制造|机械|电气)")
RE_NAME_TRAD_EARTHY = re.compile(r"(?:食品|百货|实业|商贸|纺织|水泥|建设|贸易|地产|酒店|旅游|控股|集团|发展|商业|农|牧|酒|药业|置业|城建|建工|投资|开发|百货)")
RE_NAME_ZHONG_SOE = re.compile(r"(?:^中国|^中[航电煤石油铁车建交船核铝粮海通材矿工化]|^国[投电发网安新能]|^华[电润能建润])")
RE_NAME_REGION = re.compile(
    r"(?:上海|北京|深圳|广东|浙江|江苏|四川|重庆|山东|福建|湖南|湖北|安徽|河南|河北|陕西|江西|辽宁|吉林|黑龙江|"
    r"云南|贵州|新疆|西藏|海南|广西|山西|内蒙|宁夏|青海|甘肃|苏州|杭州|南京|武汉|成都|西安|青岛|宁波|厦门|珠海|天津|"
    r"广|沪|京|深|川|渝|浙|苏|鲁|闽|湘|鄂|皖|豫|冀|陕|赣|辽|吉|黑|滇|黔|新|藏|琼|桂|晋|蒙|宁|青|甘)"
)
RE_NAME_LUCKY_DRAGON = re.compile(r"(?:龙|凤|圣|神|天|华|金|银|宝|盛|兴|福|祥|通|达|顺|旺|马|蛇|飞|腾|跃|超|霸|王)")
RE_NAME_ZODIAC_POWER = re.compile(r"(?:龙|凤|马|虎|豹|狮|鹰|鹏|鹤|蛇|飞|腾|跃|神|圣|霸|王)")
RE_NAME_AUSPICIOUS = re.compile(r"(?:福|祥|顺|旺|兴|盛|发|富|贵|吉|瑞|康|泰|恒|昌|鑫|金|银|宝|丰)")
RE_NAME_NUMBER = re.compile(r"(?:一|二|三|四|五|六|七|八|九|十|百|千|万|亿|双)")
RE_NAME_FLAGSHIP = re.compile(r"(?:华|中|国|东|大)")
RE_NAME_PREFIX_TECH = re.compile(r"^(?:XD|XR|DR|N|C|G)")
RE_GENERIC_STEMS = {"股份", "集团", "科技", "电子", "控股", "新材", "材料", "实业", "发展", "投资", "有限", "中国", "国际", "信息", "网络", "智能", "医药", "生物"}

THEME_KW_PAIRS = [
    ("芯|半导|晶圆|集成电路|光刻", ("芯", "半导", "晶", "微", "电子", "光", "电", "华")),
    ("算力|人工智能|AI|大模型|数字|信创|软件|东数西算", ("数", "信", "软", "算", "网", "云", "智", "科", "通")),
    ("机器人|减速器|工业母机|自动化|人形", ("机", "精", "智", "工", "控", "传", "动", "电", "科")),
    ("汽车|新能源车|无人驾驶|智能驾驶|汽配", ("汽", "车", "动", "轮", "摩", "机", "电", "智")),
    ("光伏|风电|储能|锂电|固态电池|新能源", ("电", "能", "光", "风", "储", "源", "新", "材", "华")),
    ("军工|航空|航天|卫星|低空|无人机|船舶", ("航", "空", "天", "军", "卫", "飞", "船", "工", "海", "防")),
    ("医药|生物|创新药|医疗|中药", ("药", "医", "生", "康", "健", "堂", "制")),
    ("通信|光通信|光模块|5G|6G|CPO", ("通", "信", "光", "联", "网", "电")),
    ("化工|化纤|新材料|稀土|有色|黄金", ("化", "材", "金", "铜", "铝", "稀", "矿", "源")),
    ("消费|食品|零售|旅游|影视|传媒|游戏", ("食", "酒", "百", "商", "游", "影", "视", "传", "媒", "游")),
    ("地产|基建|水泥|建筑", ("建", "城", "地", "置", "工", "水", "路")),
]


def _clean_name_stem(nm: str) -> str:
    s = re.sub(r"^(?:XD|XR|DR|\*?ST|S)", "", str(nm or "").strip().upper())
    return re.sub(r"[A-Za-z0-9\s]+$", "", s) if len(s) > 2 else s


def _parse_sec_time_str(s: Any) -> str:
    if s is None:
        return "99:99:99"
    ss = str(s).strip()
    if ":" in ss:
        return ss[:8]
    if ss.isdigit() and len(ss) >= 9:
        import datetime as _dt
        return _dt.datetime.fromtimestamp(int(ss)).strftime("%H:%M:%S")
    return "99:99:99"


def _code_digit_flags(c6: str) -> tuple[int, int]:
    """Return (is_lucky_pattern, ends_689)."""
    has_dup = any(c6[k] == c6[k + 1] for k in range(len(c6) - 1))
    has_seq = any(
        c6[k : k + 3] in ("012", "123", "234", "345", "456", "567", "678", "789", "987", "876", "765", "654", "543", "432", "321")
        for k in range(4)
    )
    is_lucky = int(has_dup or has_seq or c6.endswith(("88", "66", "99", "00")))
    ends_689 = int(c6[-1] in ("6", "8", "9"))
    return is_lucky, ends_689


def add_name_and_consensus_factors(
    df: pd.DataFrame,
    hub: dict[str, Any],
    end_cutoff: str = "2026-12-01",
) -> tuple[pd.DataFrame, dict[str, str], pd.Series]:
    """
    Enrich `df` with 48 strictly PIT Stock Name & Cross-Strategy Consensus Factors (<= date, <= end_cutoff).
    Returns (enriched_cols_df, dim_map_new, pit_name_series).
    """
    t0 = time.time()
    d = hub["d"]
    dates_arr = df["date"].to_numpy(dtype=str)
    pk_dates_arr = df["pk_date"].to_numpy(dtype=str)
    codes_arr = df["code"].to_numpy(dtype=str)
    static_names_arr = df["name"].to_numpy(dtype=str)
    sw2_arr = df["sw2"].to_numpy(dtype=str)
    ti_arr = df["ti_hub"].to_numpy(dtype=np.int32)
    pk_ti_arr = df["pk_ti"].to_numpy(dtype=np.int32)
    j_arr = df["j_hub"].to_numpy(dtype=np.int32)
    n_rows = len(df)
    cand_codes = set(codes_arr)
    all_dts = d["dates"]
    d2i = d["d2i"]

    # ------------------------------------------------------------------
    # 1. Load STRICTLY PIT Daily Name + Limit-Up Reason + Plate Sources (<= end_cutoff)
    # ------------------------------------------------------------------
    name_events: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    wave_info: dict[tuple[str, str], dict[str, Any]] = {}  # (dt, c6) -> info
    pioneer_first_dates: dict[str, list[str]] = defaultdict(list)  # term -> sorted dates
    kpl_plate_first: dict[str, str] = {}
    stock_past_plates: dict[str, list[tuple[str, str]]] = defaultdict(list)

    def add_nm(c6: str, dt: str, prio: int, nm: str) -> None:
        if c6 not in cand_codes:
            return
        nm_c = str(nm or "").strip().replace(" ", "")
        if not nm_c or nm_c in ("nan", "None", "null"):
            return
        if "2015-01-01" <= dt <= end_cutoff:
            name_events[c6].append((dt, prio, nm_c))

    # 1a. zt_micro_tape_5y_pit.db (prio 1)
    con_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    for dt_s, c6_r, nm_r, fst, obc, sa, pl_nm, r_desc in con_zt.execute(
        "SELECT trade_date, sec_code, sec_name, first_seal_time, open_board_count, seal_amount, plate_name, reason_desc "
        "FROM zt_micro_tape WHERE trade_date <= ?",
        (end_cutoff,),
    ):
        dt = str(dt_s)[:10]
        c6 = str(c6_r).strip().zfill(6)
        add_nm(c6, dt, 1, nm_r)
        if c6 in cand_codes:
            rec = wave_info.setdefault((dt, c6), {})
            rec["plate_zt"] = str(pl_nm or "")
            rec["reason_zt"] = str(r_desc or "")
            rec["fst"] = _parse_sec_time_str(fst)
            rec["obc"] = int(obc if obc is not None else 0)
            rec["sa"] = float(sa or 0.0)
            if pl_nm:
                stock_past_plates[c6].append((dt, str(pl_nm).split("(")[0].strip()))
    con_zt.close()

    # 1b. kpl_plates_2018_2026_merged.jsonl (prio 2)
    with open(KPL_JSONL, encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            dt = str(o["date"])[:10]
            if dt > end_cutoff:
                continue
            day_terms = set()
            for pl in o.get("plates", []):
                pn = str(pl.get("plate", "")).strip()
                if pn and pn not in kpl_plate_first:
                    kpl_plate_first[pn] = dt
                stks = pl.get("stocks", [])
                psz = len(stks)
                for s in stks:
                    if not s or not s[0]:
                        continue
                    c6 = str(s[0]).strip().zfill(6)
                    nm = str(s[1]).strip() if len(s) > 1 else ""
                    rsn = str(s[2]).strip() if len(s) > 2 else ""
                    pstr = str(s[3]).strip() if len(s) > 3 else ""
                    add_nm(c6, dt, 2, nm)
                    txt_m = f"{rsn} {nm}"
                    for m in PIONEER_TERM_RE.finditer(txt_m):
                        day_terms.add(m.group(0))
                    if c6 in cand_codes:
                        if pn:
                            stock_past_plates[c6].append((dt, pn))
                        if dt >= "2020-01-01":
                            rec = wave_info.setdefault((dt, c6), {})
                            if psz >= rec.get("kpl_psz", -1):
                                rec["kpl_psz"] = psz
                                rec["plate_kpl"] = pn
                                rec["reason_kpl"] = f"{rsn} {pstr}".strip()
            for tm in day_terms:
                pioneer_first_dates[tm].append(dt)

    # 1c. ths_pit_youzi_5y.parquet (prio 3)
    thy = pd.read_parquet(
        THS_YOUZI_PARQ,
        columns=["date", "stock_code", "stock_name", "reason_list", "cap_inflow", "org_inflow", "capital_icons_str", "dept_icons_str"],
    )
    thy["dt"] = thy["date"].astype(str).str[:10]
    thy["c6"] = thy["stock_code"].astype(str).str.zfill(6)
    thy = thy[(thy["dt"] <= end_cutoff) & thy["c6"].isin(cand_codes)].copy()
    ths_icons: dict[tuple[str, str], tuple[str, str, float, float]] = {}
    for r in thy.itertuples(index=False):
        add_nm(r.c6, r.dt, 3, r.stock_name)
        rec = wave_info.setdefault((r.dt, r.c6), {})
        if r.reason_list:
            rec["reason_ths"] = str(r.reason_list)
        ths_icons[(r.dt, r.c6)] = (
            str(r.capital_icons_str or ""),
            str(r.dept_icons_str or ""),
            float(r.cap_inflow or 0.0) if pd.notna(r.cap_inflow) else 0.0,
            float(r.org_inflow or 0.0) if pd.notna(r.org_inflow) else 0.0,
        )
    del thy

    # 1d. a_broker_reports_5y_pit.parquet (prio 4) & cninfo_ir_qa (prio 5)
    br = pd.read_parquet(BROKER_PARQ, columns=["publish_date", "code", "name"])
    br["dt"] = br["publish_date"].astype(str).str[:10]
    br["c6"] = br["code"].astype(str).str[:6].str.zfill(6)
    br = br[(br["dt"] <= end_cutoff) & br["c6"].isin(cand_codes)]
    for c6, dt, nm in zip(br["c6"], br["dt"], br["name"]):
        add_nm(c6, dt, 4, nm)
    del br

    con_ir = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    ir_qa_dts: dict[str, list[str]] = defaultdict(list)
    for c6_r, nm_r, pub_s in con_ir.execute(
        "SELECT sec_code, sec_name, pub_datetime_cst FROM ir_qa WHERE pub_datetime_cst <= ?",
        (end_cutoff + " 15:00:00",),
    ):
        c6 = str(c6_r or "").zfill(6)
        if c6 in cand_codes and pub_s:
            p_s = str(pub_s)[:19]
            add_nm(c6, p_s[:10], 5, nm_r)
            ir_qa_dts[c6].append(p_s)
    con_ir.close()

    # 1e. Live JSON snapshots (zt_pool & ths_limit_up_daily) strictly <= end_cutoff
    for p_js in sorted(THS_LU_DIR.glob("*.json")):
        dt = p_js.stem[:10]
        if dt > end_cutoff:
            continue
        try:
            obj = json.loads(p_js.read_text(encoding="utf-8"))
            for st in obj.get("stocks", []):
                c6 = str(st.get("code", "")).zfill(6)
                if c6 in cand_codes:
                    add_nm(c6, dt, 1, st.get("name", ""))
                    rec = wave_info.setdefault((dt, c6), {})
                    rec.setdefault("plate_zt", str(st.get("reason_type", "")).split("+")[0])
                    rec.setdefault("reason_zt", str(st.get("reason_type", "")))
                    if "fst" not in rec:
                        rec["fst"] = _parse_sec_time_str(st.get("first_limit_up_time"))
                    if "obc" not in rec:
                        rec["obc"] = int(st.get("open_num", 0) or 0)
                    if "sa" not in rec:
                        rec["sa"] = float(st.get("order_amount", 0.0) or 0.0)
        except Exception:
            pass

    pit_name_sorted: dict[str, tuple[list[str], list[str]]] = {}
    for c6, lst in name_events.items():
        lst.sort(key=lambda x: (x[0], x[1]))
        pit_name_sorted[c6] = ([x[0] for x in lst], [x[2] for x in lst])
    for tm in pioneer_first_dates:
        pioneer_first_dates[tm] = sorted(set(pioneer_first_dates[tm]))
    for c6 in stock_past_plates:
        stock_past_plates[c6].sort(key=lambda x: x[0])

    # ------------------------------------------------------------------
    # 2. Load STRICTLY PIT CSRC Industry (<= date, <= end_cutoff)
    # ------------------------------------------------------------------
    csrc_pit_lookup: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    if CSRC_PIT_CSV.exists():
        df_cp = pd.read_csv(CSRC_PIT_CSV, dtype=str).fillna("")
        cc_col = "sec_code" if "sec_code" in df_cp.columns else "code"
        df_cp["c6"] = df_cp[cc_col].astype(str).str[-6:].str.zfill(6)
        for r in df_cp[df_cp["c6"].isin(cand_codes)][["c6", "start_date", "end_date", "industry"]].itertuples(index=False):
            sd = str(r.start_date)[:10]
            ed = str(r.end_date)[:10] or "2099-12-31"
            if sd <= end_cutoff and r.industry:
                csrc_pit_lookup[r.c6].append((sd, min(ed, end_cutoff), str(r.industry)[:3]))
        for c6 in csrc_pit_lookup:
            csrc_pit_lookup[c6].sort(key=lambda x: (x[0], x[1]))
    csrc_l2_fallback: dict[str, str] = {}
    if CSRC_L2_CSV.exists():
        df_cl = pd.read_csv(CSRC_L2_CSV, dtype=str).fillna("")
        cc_col = "sec_code" if "sec_code" in df_cl.columns else "code"
        for c6, ind in zip(df_cl[cc_col].astype(str).str[-6:].str.zfill(6), df_cl["industry"]):
            if c6 in cand_codes and ind:
                csrc_l2_fallback[c6] = str(ind)[:3]

    # ------------------------------------------------------------------
    # 3. Load CNINFO Hard Catalyst / IR Surveys / Exchange Regulatory Letters (<= end_cutoff)
    # ------------------------------------------------------------------
    cn_hard: dict[str, list[str]] = defaultdict(list)
    cn_ma: dict[str, list[str]] = defaultdict(list)
    cn_bad: dict[str, list[str]] = defaultdict(list)
    cn_ir_survey: dict[str, list[str]] = defaultdict(list)
    ex_reg_events: dict[str, list[tuple[str, str]]] = {"SH": [], "SZ": []}

    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for sc, pub, tit in con_cn.execute(
        "SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst >= '2020-05-01' AND pub_datetime_cst <= ?",
        (end_cutoff + " 15:00:00",),
    ):
        c6 = str(sc or "").zfill(6)
        p_s, t_s = str(pub or "")[:19], str(tit or "")
        if not p_s:
            continue
        if c6 in cand_codes:
            if HARD_NOTICE_PAT.search(t_s) and not BAD_NOTICE_PAT.search(t_s):
                cn_hard[c6].append(p_s)
            if MA_PAT.search(t_s) and not BAD_NOTICE_PAT.search(t_s):
                cn_ma[c6].append(p_s)
            if BAD_NOTICE_PAT.search(t_s):
                cn_bad[c6].append(p_s)
            if IR_SURVEY_RE.search(t_s):
                cn_ir_survey[c6].append(p_s)
        if REG_INC_RE.search(t_s) and not REG_EXC_RE.search(t_s):
            ex_key = "SH" if c6.startswith("6") else "SZ"
            ex_reg_events[ex_key].append((p_s[:10], c6))
    con_cn.close()

    # Combine IR surveys + IR Q&A
    ir_all_map = {
        c6: np.array(sorted(set(cn_ir_survey.get(c6, []) + ir_qa_dts.get(c6, []))), dtype=str)
        for c6 in cand_codes
    }
    cn_hard_s = {k: np.array(sorted(set(v)), dtype=str) for k, v in cn_hard.items()}
    cn_ma_s = {k: np.array(sorted(set(v)), dtype=str) for k, v in cn_ma.items()}
    cn_bad_s = {k: np.array(sorted(set(v)), dtype=str) for k, v in cn_bad.items()}

    # Precompute daily SH/SZ 5d unique regulatory letter count
    ex_reg_by_dt: dict[tuple[str, str], set[str]] = defaultdict(set)
    for exk, lst in ex_reg_events.items():
        for dt_e, c6_e in lst:
            ex_reg_by_dt[(exk, dt_e)].add(c6_e)

    # ------------------------------------------------------------------
    # 4. Load LHB Seats (clean_lhb_5y.parquet) strictly < date (<= end_cutoff)
    # ------------------------------------------------------------------
    lhb = pd.read_parquet(
        CLEAN_LHB_PARQ,
        columns=["date", "stock_code", "is_three", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "side"],
    )
    lhb["c6"] = lhb["stock_code"].astype(str).str.zfill(6)
    lhb["dt"] = lhb["date"].astype(str).str[:10]
    lhb = lhb[lhb["c6"].isin(cand_codes) & (lhb["dt"] >= "2020-07-01") & (lhb["dt"] <= end_cutoff)].copy()
    lhb = lhb.sort_values(["dt", "c6", "is_three"])
    dept = lhb["OPERATEDEPT_NAME"].astype(str)
    is_b = lhb["side"] == "B"
    net_v = lhb["NET"].fillna(0.0).to_numpy(float)
    lhb["c_top_yz"] = (dept.str.contains(RE_TOP_YOUZI, na=False) & is_b).astype(np.int16)
    lhb["c_surf"] = (dept.str.contains(RE_DAY_SURF_V41, na=False) & is_b).astype(np.int16)
    lhb["c_quant"] = dept.str.contains(RE_QUANT_HD, na=False).astype(np.int16)
    lhb["q_net"] = np.where(lhb["c_quant"] > 0, net_v, 0.0)
    lhb["c_inst_b"] = (dept.str.contains(RE_INST, na=False) & is_b).astype(np.int16)
    lhb["inst_net"] = np.where(dept.str.contains(RE_INST, na=False), net_v, 0.0)
    lhb["c_lhasa"] = (dept.str.contains(RE_LHASA, na=False) & is_b).astype(np.int16)
    lhb["b_v"] = np.where(is_b, lhb["BUY"].fillna(0.0).to_numpy(float), 0.0)
    lhb["s_v"] = np.where(~is_b, lhb["SELL"].fillna(0.0).to_numpy(float), 0.0)
    lhb["top_yz_s"] = (dept.str.contains(RE_TOP_YOUZI, na=False) & (~is_b) & (net_v < -500e4)).astype(np.int16)

    lhb_agg = lhb.groupby(["c6", "dt"], as_index=False).agg(
        top_yz=("c_top_yz", "sum"),
        surf=("c_surf", "sum"),
        quant=("c_quant", "sum"),
        q_net=("q_net", "sum"),
        inst_b=("c_inst_b", "sum"),
        inst_net=("inst_net", "sum"),
        lhasa=("c_lhasa", "sum"),
        b_v=("b_v", "sum"),
        s_v=("s_v", "sum"),
        top_yz_s=("top_yz_s", "sum"),
    )
    lhb_by_c = {
        str(c6): (
            g["dt"].to_numpy(dtype=str),
            g["top_yz"].to_numpy(float),
            g["surf"].to_numpy(float),
            g["quant"].to_numpy(float),
            g["q_net"].to_numpy(float),
            g["inst_b"].to_numpy(float),
            g["inst_net"].to_numpy(float),
            g["lhasa"].to_numpy(float),
            g["b_v"].to_numpy(float),
            g["s_v"].to_numpy(float),
            g["top_yz_s"].to_numpy(float),
        )
        for c6, g in lhb_agg.groupby("c6", sort=False)
    }
    del lhb, lhb_agg

    # ------------------------------------------------------------------
    # 5. Precompute 1Y / 2Y Old-Monster Memory Matrices strictly <= pk_ti - 20
    # ------------------------------------------------------------------
    is_zt = d["is_zt"]
    zt_str = d["zt_streak"]
    ac_ff = d["adj_close_ff"]
    al_m = d["adj_low"]
    ah_m = d["adj_high"]
    is_turn_zt = is_zt & (ah_m > al_m + 1e-6)
    T, N = d["T"], d["N"]
    r20_mat = np.zeros((T, N), dtype=np.float32)
    r20_mat[20:] = ac_ff[20:] / np.maximum(ac_ff[:-20], 1e-6) - 1.0
    monster_day = (zt_str >= 4) | (r20_mat >= 0.80)
    m_1y = pd.DataFrame(monster_day.astype(np.float32)).rolling(250, min_periods=1).max().to_numpy(dtype=np.float32)
    m_2y = pd.DataFrame(monster_day.astype(np.float32)).rolling(500, min_periods=1).max().to_numpy(dtype=np.float32)
    zt_1y_cnt = pd.DataFrame(is_zt.astype(np.float32)).rolling(250, min_periods=1).sum().to_numpy(dtype=np.float32)

    # Helper arrays from df
    dt_pd = pd.to_datetime(df["date"])
    s30_arr = (dt_pd - pd.Timedelta(days=30)).dt.strftime("%Y-%m-%d").to_numpy()
    s90_arr = (dt_pd - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    lock10_v = pd.to_numeric(df["cs_lock10_merged"], errors="coerce").fillna(45.0).to_numpy(float)
    rfmv_v = pd.to_numeric(df["cs_real_free_mcap"], errors="coerce").fillna(30.0).to_numpy(float)
    close_v = pd.to_numeric(df["close_raw_t"], errors="coerce").fillna(10.0).to_numpy(float)
    pk_amt_v = pd.to_numeric(df["d1_pk_amt_yi"], errors="coerce").fillna(5.0).to_numpy(float)
    amt_t_v = pd.to_numeric(df["amt_t_yi"], errors="coerce").fillna(2.0).to_numpy(float)

    def _has_range(arr: np.ndarray | None, lo: str, hi: str) -> int:
        if arr is None or len(arr) == 0:
            return 0
        return int(bisect.bisect_right(arr, hi) > bisect.bisect_left(arr, lo))

    # ------------------------------------------------------------------
    # 6. Build all 48 Strictly PIT Name & Cross-Strategy Consensus Factors
    # ------------------------------------------------------------------
    out: dict[str, np.ndarray] = {}
    pit_names_out = [""] * n_rows

    # Allocate arrays
    keys_48 = [
        "nc_is_pure_outsider_causal", "nc_is_pioneer_word", "nc_has_new_kpl_plate",
        "nc_hd_lock_or_rfmv45", "nc_hd_lock_and_rfmv30", "nc_hd_price_le20", "nc_hd_price_gt35",
        "nc_hd_tech_re", "nc_hard_tech_re", "nc_event_basket_only",
        "nc_1to2_morning_ht", "nc_1to2_seal_amt_ratio", "nc_has_ir_survey_30d", "nc_has_ir_survey_90d",
        "nc_lhb_top_youzi_cnt", "nc_lhb_day_surf_cnt", "nc_lhb_quant_cnt", "nc_lhb_quant_net_ratio",
        "nc_lhb_inst_buy_cnt", "nc_lhb_inst_net_yi", "nc_lhb_youzi_net_score", "nc_3to4_ex_reg_dense",
        "nc_hd_old_face_same_plate", "nc_hd_old_face_diff_plate",
        "nc_hd_early_seal_0935", "nc_lhb_net_buy_pos", "nc_lhb_top_yz_locked", "nc_hd_turn_boards_cnt",
        "ng_name_hits_theme", "ng_name_hits_reason_exact", "ng_name_hard_tech_root", "ng_name_tech_narrow",
        "ng_name_mfg_energy", "ng_name_trad_earthy", "ng_name_pure_trad_shell", "ng_name_zhong_soe",
        "ng_name_region_prefix", "ng_name_lucky_dragon", "ng_name_zodiac_power", "ng_name_auspicious",
        "ng_name_number_root", "ng_name_len_3", "ng_name_len_4", "ng_name_short_le3",
        "ng_name_has_xd_xr_prefix", "ng_name_flagship_char",
        "ng_code_board_000", "ng_code_board_002", "ng_code_board_600", "ng_code_board_603_605", "ng_code_board_601",
        "ng_code_lucky_pattern", "ng_code_ends_689",
        "ng_old_monster_1y", "ng_old_monster_2y", "ng_old_monster_zt_cnt_1y",
    ]
    buf = {k: np.zeros(n_rows, dtype=np.float32) for k in keys_48}

    for i in range(n_rows):
        dt_i = str(dates_arr[i])
        pk_dt = str(pk_dates_arr[i])
        c6 = str(codes_arr[i])
        ti = int(ti_arr[i])
        pk_ti = int(pk_ti_arr[i])
        j = int(j_arr[i])
        sw2_s = str(sw2_arr[i])

        # 6a. Strict PIT Name asof <= dt_i
        pnm_rec = pit_name_sorted.get(c6)
        pit_nm = ""
        if pnm_rec is not None:
            idx_nm = bisect.bisect_right(pnm_rec[0], dt_i) - 1
            if idx_nm >= 0:
                pit_nm = pnm_rec[1][idx_nm]
        if not pit_nm:
            # Strip ST/XR fallback if no tape record exists prior to dt_i (0.09% rows)
            pit_nm = str(static_names_arr[i]).replace("*", "").replace("ST", "")
        pit_names_out[i] = pit_nm
        clean_nm = _clean_name_stem(pit_nm)

        # 6b. Gather Wave-1 [pk_ti-5 .. ti] PIT Plate & Reason Text
        plates_w, reasons_w = [], []
        best_fst, best_obc, max_sa = "99:99:99", 99, 0.0
        has_ths_yz = 0
        for u in range(max(0, pk_ti - 5), ti + 1):
            du = str(all_dts[u])
            wi = wave_info.get((du, c6))
            if wi:
                if wi.get("plate_kpl"): plates_w.append(wi["plate_kpl"])
                if wi.get("plate_zt"): plates_w.append(wi["plate_zt"])
                if wi.get("reason_zt"): reasons_w.append(wi["reason_zt"])
                if wi.get("reason_kpl"): reasons_w.append(wi["reason_kpl"])
                if wi.get("reason_ths"): reasons_w.append(wi["reason_ths"])
                if u <= pk_ti and wi.get("fst", "99:99:99") < best_fst:
                    best_fst = wi["fst"]
                if u <= pk_ti and wi.get("obc", 99) < best_obc:
                    best_obc = wi["obc"]
                if u <= pk_ti and wi.get("sa", 0.0) > max_sa:
                    max_sa = wi["sa"]
            ti_icon = ths_icons.get((du, c6))
            if ti_icon and du < dt_i:
                if "一线游资" in ti_icon[1] or "知名游资" in ti_icon[1]:
                    has_ths_yz += 1

        plate_str = " ".join(set(plates_w))
        reason_str = " ".join(reasons_w)
        full_theme = f"{plate_str} {reason_str} {sw2_s}".strip()

        # 6c. Strict PIT CSRC industry <= dt_i
        csrc_sec = "UNK"
        ivs = csrc_pit_lookup.get(c6)
        if ivs:
            chosen = ""
            for sd, ed, ind3 in ivs:
                if sd <= dt_i <= ed:
                    chosen = ind3
                elif sd <= dt_i and not chosen:
                    chosen = ind3
            csrc_sec = chosen or ivs[0][2]
        elif c6 in csrc_l2_fallback:
            csrc_sec = csrc_l2_fallback[c6]

        # 6d. Notices <= dt_i 14:55:00
        cut_hms = dt_i + " 14:55:00"
        has_bad_n = _has_range(cn_bad_s.get(c6), s90_arr[i], cut_hms)
        has_hard_n = _has_range(cn_hard_s.get(c6), s90_arr[i], cut_hms) and (not has_bad_n)
        has_ma_n = (_has_range(cn_ma_s.get(c6), s90_arr[i], cut_hms) or bool(MA_PAT.search(full_theme))) and (not has_bad_n)

        # Group A computations
        is_htech = bool(HARD_TECH_RE.search(full_theme))
        buf["nc_is_pure_outsider_causal"][i] = float(is_htech and (csrc_sec in CSRC_PURE_OUTSIDER) and (not (has_hard_n or has_ma_n)))

        is_pio = 0.0
        for m in PioneerIter(f"{reason_str} {pit_nm}"):
            arr_p = pioneer_first_dates.get(m.group(0))
            if arr_p:
                cnt_p = bisect.bisect_right(arr_p, dt_i)
                if 1 <= cnt_p <= 5:
                    is_pio = 1.0
                    break
        buf["nc_is_pioneer_word"][i] = is_pio

        # New KPL plate <= 15d old
        has_new_pl = 0.0
        d15_ago = all_dts[max(0, ti - 15)]
        for pl in plates_w:
            fd = kpl_plate_first.get(pl.split("(")[0].strip(), "")
            if fd and d15_ago <= fd <= dt_i:
                has_new_pl = 1.0
                break
        buf["nc_has_new_kpl_plate"][i] = has_new_pl

        buf["nc_hd_lock_or_rfmv45"][i] = float((lock10_v[i] >= 45.0) or (rfmv_v[i] >= 45.0))
        buf["nc_hd_lock_and_rfmv30"][i] = float((lock10_v[i] >= 40.0) and (rfmv_v[i] >= 30.0))
        buf["nc_hd_price_le20"][i] = float(close_v[i] <= 20.0)
        buf["nc_hd_price_gt35"][i] = float(close_v[i] > 35.0)
        buf["nc_hd_tech_re"][i] = float(bool(TECH_HD_RE.search(f"{plate_str} {reason_str}")))
        buf["nc_hard_tech_re"][i] = float(bool(HARD_TECH_RE.search(f"{plate_str} {reason_str}")))
        ev_hits = [p for p in plates_w if p in EVENT_BASKET_SET]
        buf["nc_event_basket_only"][i] = float(bool(ev_hits) and len(ev_hits) == len(plates_w))

        buf["nc_1to2_morning_ht"][i] = float((best_obc == 1) and (best_fst <= "10:30:00"))
        buf["nc_1to2_seal_amt_ratio"][i] = float(max_sa / max(pk_amt_v[i] * 1e8, 1e6)) if max_sa > 0 else 0.0
        buf["nc_hd_early_seal_0935"][i] = float(best_fst <= "09:35:00")
        buf["nc_hd_turn_boards_cnt"][i] = float(np.sum(is_turn_zt[max(0, pk_ti - 5) : pk_ti + 1, j]))
        buf["nc_has_ir_survey_30d"][i] = float(_has_range(ir_all_map.get(c6), s30_arr[i], cut_hms))
        buf["nc_has_ir_survey_90d"][i] = float(_has_range(ir_all_map.get(c6), s90_arr[i], cut_hms))

        # LHB strictly [pk_date .. dt_i - 1]
        lt = lhb_by_c.get(c6)
        if lt is not None:
            lo_l = bisect.bisect_left(lt[0], pk_dt)
            hi_l = bisect.bisect_left(lt[0], dt_i)
            lo_pk = bisect.bisect_left(lt[0], str(all_dts[max(0, pk_ti - 3)]))
            hi_pk = bisect.bisect_right(lt[0], pk_dt)
            if hi_l > lo_l:
                tyz = float(np.sum(lt[1][lo_l:hi_l]))
                srf = float(np.sum(lt[2][lo_l:hi_l]))
                qnt = float(np.sum(lt[3][lo_l:hi_l]))
                qnt_net = float(np.sum(lt[4][lo_l:hi_l]))
                ins_b = float(np.sum(lt[5][lo_l:hi_l]))
                ins_net = float(np.sum(lt[6][lo_l:hi_l]))
                lhs_c = float(np.sum(lt[7][lo_l:hi_l]))
                b_sum = float(np.sum(lt[8][lo_l:hi_l]))
                s_sum = float(np.sum(lt[9][lo_l:hi_l]))
                buf["nc_lhb_top_youzi_cnt"][i] = tyz
                buf["nc_lhb_day_surf_cnt"][i] = srf
                buf["nc_lhb_quant_cnt"][i] = qnt
                buf["nc_lhb_quant_net_ratio"][i] = float(qnt_net / max(amt_t_v[i] * 1e8, 1e7))
                buf["nc_lhb_inst_buy_cnt"][i] = ins_b
                buf["nc_lhb_inst_net_yi"][i] = float(ins_net / 1e8)
                buf["nc_lhb_youzi_net_score"][i] = float(tyz + min(has_ths_yz, 2) - srf - 2.0 * (lhs_c >= 2))
                buf["nc_lhb_net_buy_pos"][i] = float((b_sum > 0) and (b_sum - s_sum > 0))
            if hi_pk > lo_pk:
                pk_tyz = float(np.sum(lt[1][lo_pk:hi_pk]))
                hi_aft = bisect.bisect_left(lt[0], dt_i)
                s_tyz = float(np.sum(lt[10][hi_pk:hi_aft])) if hi_aft > hi_pk else 0.0
                buf["nc_lhb_top_yz_locked"][i] = float(pk_tyz > 0 and s_tyz == 0)

        # Exchange 5d reg dense
        exk = "SH" if c6.startswith("6") else "SZ"
        uniq_reg = set()
        for u in range(max(0, ti - 4), ti + 1):
            uniq_reg |= ex_reg_by_dt.get((exk, str(all_dts[u])), set())
        buf["nc_3to4_ex_reg_dense"][i] = float(len(uniq_reg) >= 2)

        # Old face same vs diff plate (45..500d prior to pk_dt)
        past_p = stock_past_plates.get(c6)
        if past_p and plates_w:
            d45 = all_dts[max(0, pk_ti - 30)]
            d500 = all_dts[max(0, pk_ti - 350)]
            hist_set = {p for dt_p, p in past_p if d500 <= dt_p <= d45}
            if hist_set:
                cur_set = {p.split("(")[0].strip() for p in plates_w if p}
                if cur_set & hist_set:
                    buf["nc_hd_old_face_same_plate"][i] = 1.0
                else:
                    buf["nc_hd_old_face_diff_plate"][i] = 1.0

        # Group B: Stock Name & Identity Genes (strictly pit_nm!)
        # 1) Name hits theme/reason
        hit_kw = 0.0
        for th_pat, nm_chars in THEME_KW_PAIRS:
            if re.search(th_pat, full_theme) and any(ch in clean_nm for ch in nm_chars):
                hit_kw = 1.0
                break
        buf["ng_name_hits_theme"][i] = hit_kw

        # 2) Exact 2-char stem overlap between clean_nm and reason/plate
        exact_hit = 0.0
        if len(clean_nm) >= 2 and (reason_str or plate_str):
            comb_r = f"{plate_str} {reason_str}"
            for k in range(len(clean_nm) - 1):
                bi_g = clean_nm[k : k + 2]
                if bi_g not in RE_GENERIC_STEMS and bi_g in comb_r:
                    exact_hit = 1.0
                    break
        buf["ng_name_hits_reason_exact"][i] = exact_hit

        has_ht_root = bool(RE_NAME_HARD_TECH.search(clean_nm))
        has_trad_root = bool(RE_NAME_TRAD_EARTHY.search(clean_nm))
        buf["ng_name_hard_tech_root"][i] = float(has_ht_root)
        buf["ng_name_tech_narrow"][i] = float(bool(RE_NAME_TECH_NARROW.search(clean_nm)))
        buf["ng_name_mfg_energy"][i] = float(bool(RE_NAME_MFG_ENERGY.search(clean_nm)))
        buf["ng_name_trad_earthy"][i] = float(has_trad_root)
        buf["ng_name_pure_trad_shell"][i] = float(has_trad_root and (not has_ht_root))
        buf["ng_name_zhong_soe"][i] = float(bool(RE_NAME_ZHONG_SOE.search(clean_nm)))
        buf["ng_name_region_prefix"][i] = float(bool(RE_NAME_REGION.search(clean_nm)))
        buf["ng_name_lucky_dragon"][i] = float(bool(RE_NAME_LUCKY_DRAGON.search(clean_nm)))
        buf["ng_name_zodiac_power"][i] = float(bool(RE_NAME_ZODIAC_POWER.search(clean_nm)))
        buf["ng_name_auspicious"][i] = float(bool(RE_NAME_AUSPICIOUS.search(clean_nm)))
        buf["ng_name_number_root"][i] = float(bool(RE_NAME_NUMBER.search(clean_nm)))
        buf["ng_name_len_3"][i] = float(len(clean_nm) == 3)
        buf["ng_name_len_4"][i] = float(len(clean_nm) == 4)
        buf["ng_name_short_le3"][i] = float(len(clean_nm) <= 3)
        buf["ng_name_has_xd_xr_prefix"][i] = float(bool(RE_NAME_PREFIX_TECH.search(pit_nm.upper())))
        buf["ng_name_flagship_char"][i] = float(bool(RE_NAME_FLAGSHIP.search(clean_nm)))

        buf["ng_code_board_000"][i] = float(c6.startswith("000"))
        buf["ng_code_board_002"][i] = float(c6.startswith("002"))
        buf["ng_code_board_600"][i] = float(c6.startswith("600"))
        buf["ng_code_board_603_605"][i] = float(c6.startswith(("603", "605")))
        buf["ng_code_board_601"][i] = float(c6.startswith("601"))
        lk, e689 = _code_digit_flags(c6)
        buf["ng_code_lucky_pattern"][i] = float(lk)
        buf["ng_code_ends_689"][i] = float(e689)

        # Old monster memory strictly <= pk_ti - 20
        old_idx = max(0, pk_ti - 20)
        buf["ng_old_monster_1y"][i] = float(m_1y[old_idx, j])
        buf["ng_old_monster_2y"][i] = float(m_2y[old_idx, j])
        buf["ng_old_monster_zt_cnt_1y"][i] = float(zt_1y_cnt[old_idx, j])

    dim_map_new: dict[str, str] = {}
    for k in keys_48:
        dim_map_new[k] = "D20_cross_strat_consensus" if k.startswith("nc_") else "D21_name_identity_genes"

    out_df = pd.DataFrame(buf, index=df.index)
    print(f"[Name&Consensus] Built {len(keys_48)} strictly PIT factors in {time.time()-t0:.2f}s (cutoff={end_cutoff}).")
    return out_df, dim_map_new, pd.Series(pit_names_out, index=df.index, name="pit_name")


def PioneerIter(txt: str):
    return PIONEER_TERM_RE.finditer(txt)
