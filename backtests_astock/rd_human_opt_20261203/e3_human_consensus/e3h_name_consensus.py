#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3h_name_consensus.py — Strictly PIT Stock Name Genes, 20cm Board Identity, Old-Monster Memory,
and Cross-Strategy Pre-Strategy Consensus Factors (70 unique PIT factors, drift-free 2020-2026).

Zero yfinance (D12). Zero inst_beta_20261127. All SQLite strictly ?mode=ro.
Drift-free sources across all 2020-2026 years:
  - PIT stock names: cninfo non-template title prefixes + zt_micro_tape + ths_pit_youzi
  - Hard catalysts: flash_news_5y_pit.db (303k-532k/yr) + a_earnings_preannounce_pit (3.5k-7.3k/yr)
  - IR Q&A: cninfo_ir_qa_5y_pit.db (1.4k-3.3k/yr) with explicit denial stripping
  - Reg/Tox residual counts: pit_reg_tox_notices_5y_complete.parquet (uniform 5Y)
Zero guba/xueqiu_guba_5y_pit.db, zero kpl_elo_5d.
"""
from __future__ import annotations

import pickle
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
ZT_TAPE_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
YOUZI_PARQ = DATA_DIR / "ths_pit_youzi_5y.parquet"
LHB_PARQ = DATA_DIR / "clean_lhb_5y.parquet"
CSRC_PIT_CSV = DATA_DIR / "csrc_industry_pit_clean.csv"
PREANN_PARQ = DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"

CLEAN_PFX_RE = re.compile(r"^(?:\*ST|ST|N|C|XD|XR|DR|\?)+")
CLEAN_SFX_RE = re.compile(r"(?:-[UWV]+|U|W)$")
CN_TITLE_NAME_RE = re.compile(r"^((?:\*ST|ST|N|C)?[\u4e00-\u9fa5A-Za-z0-9]{2,8})[:：]")

RE_HARDTECH_ROOT = re.compile(
    r"(?:科技|智能|电子|芯|微|光|通|数|信|软|算|网|云|机|精|电|能|航|军|药|生物|智|导|控|测|仪)"
)
RE_AICHIP_ROOT = re.compile(r"(?:芯|微|算|光|智|数|软|云|讯|网|机器人|航|星|硅|晶)")
RE_TRAD_SOIL_ROOT = re.compile(
    r"(?:食品|百货|实业|商贸|纺织|水泥|建设|地产|酒店|农业|控股|集团|物业|交通|贸易|园林|装饰|服饰|家居|包装|印务|建材|物流|农|牧|酒|茶|糖|纸|建)"
)
RE_ZHONG_PREFIX = re.compile(r"^(?:中|国|央|华)")
RE_REGION_PREFIX = re.compile(
    r"^(?:上海|北京|深圳|广东|浙江|江苏|四川|山东|湖北|湖南|安徽|河南|河北|福建|重庆|苏州|杭州|南京|武汉|西安|成都|宁波|广州|珠海|厦门|无锡|青岛|大连|沈阳|长沙|合肥|昆明|贵阳|海|粤|鲁|浙|苏|沪|京|川|湘|鄂|皖|闽|渝|赣|晋|陕|甘|琼|辽|吉|黑|蒙|桂|宁|新|藏|津|冀)"
)
RE_NUM_ROOT = re.compile(r"[一二三四五六七八九十百千万亿双半单]")
RE_MYSTIC_LUCKY = re.compile(r"(?:龙|凤|飞|腾|天|神|星|金|银|宝|福|瑞|祥|盛|兴|华|鼎|泰|恒|顺|旺|鸿|麟|鹏|宇|阳|日|东方)")
RE_SHARES_SFX = re.compile(r"(?:股份|集团|实业|控股|高科|发展|投资|企业)$")
RE_TECH_SFX = re.compile(r"(?:科技|智能|电子|信息|软件|通信|网络|生物|医药|新材|精密|机电|激光|光学|医疗|仪器|数据|系统|技术|微电|半导体)$")
RE_EN_ALPHA = re.compile(r"[A-Za-z]")
RE_COLOR_METAL = re.compile(r"(?:金|银|铜|铁|锡|锂|钴|镍|铂|红|蓝|绿|紫|黑|白|青|镁|铝|钨|稀)")
RE_ANIMAL_BIO = re.compile(r"(?:龙|虎|狮|鹰|鹏|鹤|马|牛|羊|鱼|蜂|海|山|川|河|江|湖|峰|林|森|花|草|木|松|竹|梅)")
RE_INSTITUTE = re.compile(r"(?:中科|科|研|院|工大|华工|南大|北理|交大|清|复|同济|航|光机|微电|理工|大学)")
RE_MATERIAL = re.compile(r"(?:新材|材料|光学|光电|激光|晶体|磁|膜|硅|碳|塑|胶|玻)")
RE_EQUIP = re.compile(r"(?:装备|精密|仪器|仪表|测控|数控|机床|传感|伺服|自动化|机械|工控|机电|机器人)")

THEME_NAME_RX: dict[str, re.Pattern[str]] = {
    "芯片半导体": re.compile(r"(?:芯|微|半|电|晶|硅|测|光|科|器|纳|达|集)"),
    "算力CPO": re.compile(r"(?:算|光|通|讯|数|云|网|联|服|电|源|冷|科)"),
    "人工智能": re.compile(r"(?:智|算|数|软|网|云|讯|科|息|能|AI|AIGC)"),
    "AI应用": re.compile(r"(?:智|软|数|网|媒|息|云|端|视|文|医|教|科)"),
    "机器人": re.compile(r"(?:机|智|控|精|动|器|传|感|轴|齿|工|自|备)"),
    "低空经济": re.compile(r"(?:航|飞|空|天|翼|机|导|通|联|电|动|雷)"),
    "商业航天": re.compile(r"(?:航|星|天|空|箭|导|遥|测|雷|通|卫|海)"),
    "华为鸿蒙": re.compile(r"(?:智|软|信|数|鸿|联|科|网|云|通|电|算)"),
    "锂电固态": re.compile(r"(?:锂|电|能|源|材|钠|镍|钴|碳|膜|箔|池|新)"),
    "储能电网": re.compile(r"(?:电|能|储|网|变|源|配|压|控|特|明|智)"),
    "新能源汽车": re.compile(r"(?:汽|车|电|能|充|动|驱|热|新|精|机)"),
    "汽车零部件": re.compile(r"(?:汽|车|精|密|铸|件|轴|齿|轮|灯|底|塑)"),
    "智能驾驶": re.compile(r"(?:智|驾|车|汽|控|感|雷|达|网|图|视|通)"),
    "消费电子": re.compile(r"(?:电|声|光|学|智|屏|精|密|创|达|果|穿|戴)"),
    "PCB元器件": re.compile(r"(?:电|板|路|容|阻|感|器|光|显|材|玻|箔|纤)"),
    "通信": re.compile(r"(?:通|信|讯|网|联|光|射|频|天|线|基|数)"),
    "数字经济软件": re.compile(r"(?:数|软|信|网|云|安|政|科|智|算|据|息)"),
    "光伏": re.compile(r"(?:光|伏|能|阳|硅|电|源|材|晶|玻|膜|银)"),
    "风电": re.compile(r"(?:风|电|能|海|缆|叶|轴|塔|重|工|装)"),
    "核电聚变": re.compile(r"(?:核|电|能|阀|材|装|重|工|磁|冷|压)"),
    "氢能": re.compile(r"(?:氢|能|燃|池|电|气|储|槽|阀|科|新)"),
    "工业母机自动化": re.compile(r"(?:机|床|工|装|精|密|控|刀|自|动|仪|器|测)"),
    "军工": re.compile(r"(?:军|航|空|天|船|海|防|兵|雷|导|弹|卫|特|装)"),
    "医药创新药": re.compile(r"(?:药|医|生|物|康|诺|健|肽|因|苗|赛|博|凯)"),
    "医疗器械": re.compile(r"(?:医|疗|器|械|诊|断|影|像|健|康|脑|视|科)"),
    "化工新材料": re.compile(r"(?:化|新材|材|料|硅|氟|磷|碳|纤|塑|胶|膜|胺|工)"),
    "有色稀土": re.compile(r"(?:稀|土|磁|金|铝|铜|锂|钴|镍|钨|锑|矿|业|材)"),
    "电网电力公用": re.compile(r"(?:电|能|力|煤|气|油|水|环|保|固|热|源)"),
    "传媒游戏短剧": re.compile(r"(?:传|媒|游|戏|影|视|文|化|漫|剧|广|告|娱|乐)"),
    "金融科技券商": re.compile(r"(?:金|融|证|券|保|险|付|财|税|信|数|科|银)"),
    "并购国改": re.compile(r"(?:中|国|控|股|实|业|发|展|集|团|投|资|建)"),
    "基建轨交工程": re.compile(r"(?:建|工|程|轨|交|铁|路|水|利|桥|隧|机|械|筑)"),
    "地产链家居": re.compile(r"(?:地|产|房|装|修|饰|家|居|厨|电|建|材|园|林)"),
    "大消费零售": re.compile(r"(?:食|品|酒|茶|奶|零|售|商|贸|服|饰|游|宠|物|农|牧)"),
}

# Drift-free flash news hard-catalyst regexes
FN_MA_RE = re.compile(r"(?:拟收购|重大资产重组|重组|收购.*?股权|股权转让|控制权变更|实控人变更|资产注入|并购)")
FN_CT_RE = re.compile(r"(?:中标|大单|重大合同|签订.*?合同|签约|定点|供货协议|战略合作|批量供货|量产|获批|投产)")
FN_NEG_RE = re.compile(r"(?:不涉及|不存在|未筹划|澄清|终止|取消|放弃|减持|预亏|亏损|立案|问询|监管)")

REG_RISK_RE = re.compile(r"(?:监管函|关注函|问询函|监管工作函|通报批评|公开谴责|立案|风险提示)")
REG_EXC_RE = re.compile(r"(?:回复|取消|撤销|解除|不予)")
TOX_RISK_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")

CSRC_HARDTECH_PREFIXES = ("C39", "I65", "C35", "C38", "C37", "C40", "C27", "M73", "M74", "I64")
CSRC_PURE_OUTSIDER_PREFIXES = (
    "A01", "A02", "A03", "A04", "A05", "D44", "D45", "D46",
    "E47", "E48", "E49", "E50", "F51", "F52", "G53", "G54", "G55", "G56", "G58", "G59",
    "H61", "H62", "K70", "L72", "N77", "N78",
    "C13", "C14", "C15", "C17", "C18", "C19", "C20", "C21", "C22", "C23", "C24",
)
HARD_TECH_THEMES = {
    "芯片半导体", "算力CPO", "人工智能", "AI应用", "机器人", "低空经济", "商业航天",
    "华为鸿蒙", "智能驾驶", "消费电子", "PCB元器件", "通信", "数字经济软件", "工业母机自动化", "军工",
}
PIONEER_TERM_RE = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9]{2,6}(?:技术|材料|芯片|器件|电池|系统|模块|光模块|算法|模型|协议|机器人|雷达|卫星|算力|液冷))"
)
DAY_SURF_SEAT_RE = re.compile(
    r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|国泰.*宜昌|佛山绿景路|佛山季华|江阴.*营业部|苏州.*营业部|苏南分公司)"
)


def _clean_name_base(raw: str) -> str:
    s = CLEAN_PFX_RE.sub("", str(raw or "").strip())
    s = CLEAN_SFX_RE.sub("", s)
    return s.strip()


def build_name_consensus_ctx(d: dict[str, Any], end_cutoff: str | None = "2026-12-01") -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"trunc_{end_cutoff}" if end_cutoff else "full"
    cpath = CACHE_DIR / f"e3h_name_consensus_ctx_{tag}.pkl"
    if cpath.exists():
        with open(cpath, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    dates = d["dates"]
    d2i, c2j = d["d2i"], d["c2j"]
    T, N = d["T"], d["N"]

    def _safe_ti(pub_s: str, cut_hh: str = "14:45:00") -> int | None:
        dt_s = pub_s[:10]
        hh = pub_s[11:19] if len(pub_s) >= 19 else "00:00:00"
        if dt_s not in d2i:
            idx = int(np.searchsorted(dates, dt_s, side="left"))
            return idx if idx < T else None
        if hh >= cut_hh:
            idx = int(np.searchsorted(dates, dt_s, side="right"))
            return idx if idx < T else None
        return d2i[dt_s]

    print(f"[NameConsensus Ctx 1/4] Building strict PIT names (cutoff={end_cutoff})...", flush=True)
    name_events: dict[int, list[tuple[int, str]]] = defaultdict(list)
    zt_tape_by_ti_th_words: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    zt_tape_drag_chars: dict[int, set[str]] = defaultdict(set)
    zt_hist_reasons_by_j: dict[int, list[tuple[int, str]]] = defaultdict(list)
    pioneer_first_seen: dict[str, list[int]] = defaultdict(list)

    con_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    q_zt = "SELECT trade_date, sec_code, sec_name, board_count, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date >= '2020-08-24'"
    if end_cutoff:
        q_zt += f" AND trade_date <= '{end_cutoff}'"
    for tdt, sc, snm, bcnt, pname, rdesc in con_zt.execute(q_zt):
        c6 = str(sc).zfill(6)
        jj = c2j.get(c6)
        ti_z = d2i.get(str(tdt)[:10])
        if jj is None or ti_z is None:
            continue
        sn_s = str(snm or "").strip()
        if sn_s:
            name_events[jj].append((ti_z, sn_s))
        txt_r = f"{pname or ''} {rdesc or ''}"
        if txt_r.strip():
            zt_hist_reasons_by_j[jj].append((ti_z, txt_r))
            for m in PIONEER_TERM_RE.finditer(txt_r):
                pioneer_first_seen[m.group(1)].append(ti_z)
        if bcnt is not None and int(bcnt) >= 2 and sn_s:
            csn = _clean_name_base(sn_s)
            if csn:
                zt_tape_drag_chars[ti_z].add(csn[0])
                zt_tape_drag_chars[ti_z].add(csn[-1])
        if pname and rdesc:
            pl_s = str(pname).strip()
            for tok in re.findall(r"[\u4e00-\u9fa5]{2,4}", str(rdesc)[:80]):
                zt_tape_by_ti_th_words[ti_z][pl_s].add(tok)
    con_zt.close()

    if YOUZI_PARQ.exists():
        yz_df = pd.read_parquet(YOUZI_PARQ, columns=["date", "stock_code", "stock_name"])
        yz_df["dt"] = yz_df["date"].astype(str).str[:10]
        if end_cutoff:
            yz_df = yz_df[yz_df["dt"] <= end_cutoff]
        for r in yz_df.itertuples(index=False):
            jj = c2j.get(str(r.stock_code).zfill(6))
            ti_y = d2i.get(r.dt)
            sn_s = str(r.stock_name or "").strip()
            if jj is not None and ti_y is not None and sn_s:
                name_events[jj].append((ti_y, sn_s))
        del yz_df

    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    q_cn = "SELECT sec_code, pub_datetime_cst, title FROM notices WHERE substr(sec_code,1,2) IN ('30','68')"
    if end_cutoff:
        q_cn += f" AND substr(pub_datetime_cst,1,10) <= '{end_cutoff}'"
    for sc, pdt, ttl in con_cn.execute(q_cn):
        jj = c2j.get(str(sc).zfill(6))
        if jj is None:
            continue
        pub_s = str(pdt or "")[:19]
        if len(pub_s) < 10:
            continue
        ti_c = _safe_ti(pub_s, "14:45:00")
        if ti_c is None:
            continue
        t_s = str(ttl or "").strip()
        if not t_s.startswith("【"):
            m_nm = CN_TITLE_NAME_RE.match(t_s)
            if m_nm:
                cand_nm = m_nm.group(1).strip()
                if not any(bad in cand_nm for bad in ("关于", "公告", "报告", "业绩", "股票", "提示", "回复", "董事会", "监事会")):
                    name_events[jj].append((ti_c, cand_nm))
    con_cn.close()

    name_tl: dict[int, tuple[np.ndarray, list[str]]] = {}
    for jj, evs in name_events.items():
        evs.sort(key=lambda x: x[0])
        ded_t, ded_n = [], []
        for t_i, nm_s in evs:
            if ded_t and ded_t[-1] == t_i:
                ded_n[-1] = nm_s
            else:
                ded_t.append(t_i)
                ded_n.append(nm_s)
        name_tl[jj] = (np.asarray(ded_t, dtype=np.int32), ded_n)

    pioneer_tis: dict[str, np.ndarray] = {
        w: np.unique(np.asarray(lst, dtype=np.int32)) for w, lst in pioneer_first_seen.items() if len(lst) >= 2
    }

    print("[NameConsensus Ctx 2/4] Drift-free Flash News hard catalysts, Preannounce amplitude, Reg/Tox...", flush=True)
    # Build stock-name trie from earliest PIT clean names for fast flash_news matching
    c20_js = set(np.flatnonzero((d["board_id"] == 2) | (d["board_id"] == 3)).tolist())
    ambig_2 = {"中国", "东方", "南方", "北方", "西部", "长城", "建设", "发展", "科技", "信息", "电子", "能源", "医药", "智能", "数字", "数据", "网络", "软件", "材料", "新材", "股份", "集团", "环保", "生物", "医疗", "装备", "光电", "通信", "精密", "航天"}
    nm_to_j: dict[str, int] = {}
    for jj in c20_js:
        tl = name_tl.get(jj)
        if not tl:
            continue
        for nm_raw in set(tl[1]):
            cn = _clean_name_base(nm_raw)
            if len(cn) >= 2 and (len(cn) >= 3 or cn not in ambig_2):
                nm_to_j[cn] = jj
    code_to_j = {str(d["codes"][j]): j for j in c20_js}
    len_set = sorted({len(k) for k in nm_to_j}, reverse=True)

    fn_ma = np.zeros((T, N), dtype=np.int8)
    fn_ct = np.zeros((T, N), dtype=np.int8)
    con_fn = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
    hi_fn = min(end_cutoff, "2026-12-01") if end_cutoff else "2026-12-01"
    q_fn = f"SELECT substr(pub_datetime_cst,1,19), title FROM flash_news WHERE pub_datetime_cst >= '2020-08-24' AND substr(pub_datetime_cst,1,10) <= '{hi_fn}'"
    for pub_s, ttl in con_fn.execute(q_fn):
        if not ttl or not pub_s:
            continue
        is_ma_h = bool(FN_MA_RE.search(ttl))
        is_ct_h = bool(FN_CT_RE.search(ttl))
        if not (is_ma_h or is_ct_h) or FN_NEG_RE.search(ttl):
            continue
        matched: set[int] = set()
        L = len(ttl)
        for i in range(L - 1):
            for ln in len_set:
                if i + ln <= L:
                    jh = nm_to_j.get(ttl[i : i + ln])
                    if jh is not None:
                        matched.add(jh)
                        break
        if "30" in ttl or "688" in ttl or "689" in ttl:
            for cm in re.findall(r"(?:30[01]\d{3}|68[89]\d{3})", ttl):
                jc = code_to_j.get(cm)
                if jc is not None:
                    matched.add(jc)
        if not matched:
            continue
        ti_r = _safe_ti(str(pub_s), "14:45:00")
        if ti_r is None:
            continue
        for jm in matched:
            if is_ma_h: fn_ma[ti_r, jm] = 1
            if is_ct_h: fn_ct[ti_r, jm] = 1
    con_fn.close()
    hc_ma_5d = pd.DataFrame(fn_ma).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    hc_ct_5d = pd.DataFrame(fn_ct).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)

    # Preannounce positive & high-growth amplitude (>=50% or turnaround) trailing 5d & 30d
    hc_ea = np.zeros((T, N), dtype=np.int8)
    pre_amp_ge50 = np.zeros((T, N), dtype=np.int8)
    if PREANN_PARQ.exists():
        pa = pd.read_parquet(PREANN_PARQ, columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE", "ADD_AMP_LOWER"])
        pa["dt"] = pa["NOTICE_DATE"].astype(str).str[:10]
        pa = pa[(pa["dt"] >= "2020-06-01") & pa["SECURITY_CODE"].astype(str).str.startswith(("30", "68"))]
        if end_cutoff:
            pa = pa[pa["dt"] <= end_cutoff]
        for r in pa.itertuples(index=False):
            jj = c2j.get(str(r.SECURITY_CODE).zfill(6))
            if jj is None:
                continue
            pt = str(r.PREDICT_TYPE or "")
            amp = float(r.ADD_AMP_LOWER) if pd.notna(r.ADD_AMP_LOWER) else 0.0
            ti_p = int(np.searchsorted(dates, r.dt, side="left"))
            if ti_p >= T:
                continue
            if any(w in pt for w in ("预增", "略增", "扭亏", "续盈")):
                hc_ea[ti_p, jj] = 1
            if amp >= 50.0 or ("扭亏" in pt):
                pre_amp_ge50[ti_p, jj] = 1
        del pa
    hc_ea_5d = pd.DataFrame(hc_ea).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    pre_amp_ge50_30d = pd.DataFrame(pre_amp_ge50).rolling(30, min_periods=1).max().to_numpy(dtype=np.int8)

    # Uniform 5Y CNINFO IR QA positive counts (30d & 90d)
    ir_qa_pos = np.zeros((T, N), dtype=np.int8)
    for c6, safe_dt, is_den, is_pos in d["ir_qa_records"]:
        if not is_den:
            ti_r, jj_r = d2i.get(safe_dt), c2j.get(c6)
            if ti_r is not None and jj_r is not None:
                ir_qa_pos[ti_r, jj_r] += 1
    ir_surv_30d = pd.DataFrame(ir_qa_pos).rolling(30, min_periods=1).sum().to_numpy(dtype=np.int16)
    ir_surv_90d = pd.DataFrame(ir_qa_pos).rolling(90, min_periods=1).sum().to_numpy(dtype=np.int16)

    # Uniform 5Y pit_reg_tox_notices_5y_complete.parquet for residual 30d reg & 180d tox counts
    reg_evt = np.zeros((T, N), dtype=np.int8)
    tox_evt = np.zeros((T, N), dtype=np.int8)
    if REG_TOX_PARQ.exists():
        rtx = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
        for r in rtx.itertuples(index=False):
            c6 = str(r.sec_code).zfill(6)
            jj = c2j.get(c6)
            if jj is None:
                continue
            pub_s = str(r.pub_datetime_cst or "")[:19]
            if not pub_s or (end_cutoff and pub_s[:10] > end_cutoff):
                continue
            ti_r = _safe_ti(pub_s, "14:45:00")
            if ti_r is None:
                continue
            t_s = str(r.title or "")
            if REG_RISK_RE.search(t_s) and not REG_EXC_RE.search(t_s):
                reg_evt[ti_r, jj] = 1
            if TOX_RISK_RE.search(t_s):
                tox_evt[ti_r, jj] = 1
        del rtx
    reg_30d_cnt = pd.DataFrame(reg_evt).rolling(30, min_periods=1).sum().to_numpy(dtype=np.int16)
    tox_180d_cnt = pd.DataFrame(tox_evt).rolling(180, min_periods=1).sum().to_numpy(dtype=np.int16)

    print("[NameConsensus Ctx 3/4] CSRC industry codes, LHB seats & 20cm monster memory...", flush=True)
    csrc_events: dict[int, tuple[np.ndarray, list[str]]] = {}
    if CSRC_PIT_CSV.exists():
        cs = pd.read_csv(CSRC_PIT_CSV, usecols=["sec_code", "industry", "start_date"], dtype=str).fillna("")
        cs["sd"] = cs["start_date"].str[:10]
        if end_cutoff:
            cs = cs[cs["sd"] <= end_cutoff]
        tmp_cs: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for r in cs.itertuples(index=False):
            jj = c2j.get(str(r.sec_code).strip().zfill(6))
            ind = str(r.industry or "").strip()
            if jj is None or not ind:
                continue
            ti_s = int(np.searchsorted(dates, r.sd, side="left"))
            if ti_s < T:
                tmp_cs[jj].append((ti_s, ind[:3]))
        for jj, lst in tmp_cs.items():
            lst.sort(key=lambda x: x[0])
            csrc_events[jj] = (np.asarray([x[0] for x in lst], dtype=np.int32), [x[1] for x in lst])

    lhb_surf_flag = np.zeros((T, N), dtype=np.int8)
    lhb_appear_1d = np.zeros((T, N), dtype=np.int8)
    if LHB_PARQ.exists():
        lh = pd.read_parquet(LHB_PARQ, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY"])
        lh["dt"] = lh["TRADE_DATE"].astype(str).str[:10]
        lh = lh[lh["dt"] >= "2019-06-01"]
        if end_cutoff:
            lh = lh[lh["dt"] <= end_cutoff]
        lh["c6"] = lh["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
        lh = lh[lh["c6"].isin(c2j)]
        for r in lh.itertuples(index=False):
            jj = c2j.get(r.c6)
            ti_l = d2i.get(r.dt)
            if jj is None or ti_l is None:
                continue
            lhb_appear_1d[ti_l, jj] = 1
            if float(r.BUY or 0.0) > 0 and DAY_SURF_SEAT_RE.search(str(r.OPERATEDEPT_NAME or "")):
                lhb_surf_flag[ti_l, jj] = 1
        del lh
    lhb_surf_5d = pd.DataFrame(lhb_surf_flag).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    lhb_mem_1y = pd.DataFrame(lhb_appear_1d).rolling(250, min_periods=1).sum().to_numpy(dtype=np.int16)

    is20_zt = (d["is_20_mat"] & d["is_zt"] & d["has_trade"]).astype(np.float32)
    zt20_1y = pd.DataFrame(is20_zt).rolling(250, min_periods=1).sum().to_numpy(dtype=np.int16)
    zt20_2y = pd.DataFrame(is20_zt).rolling(500, min_periods=1).sum().to_numpy(dtype=np.int16)
    r5_ge50 = ((d["r5"] >= 0.50) | (d["streak"] >= 2)).astype(np.float32)
    mon20_1y = pd.DataFrame(r5_ge50).rolling(250, min_periods=1).max().to_numpy(dtype=np.int8)

    zt_words_day: dict[int, set[str]] = {}
    for ti_k, pmap in zt_tape_by_ti_th_words.items():
        u = set()
        for ws in pmap.values():
            u |= ws
        zt_words_day[ti_k] = u

    out = {
        "name_tl": name_tl,
        "csrc_events": csrc_events,
        "zt_tape_drag_chars": dict(zt_tape_drag_chars),
        "zt_words_day": zt_words_day,
        "zt_hist_reasons_by_j": dict(zt_hist_reasons_by_j),
        "pioneer_tis": pioneer_tis,
        "hc_ma_5d": hc_ma_5d, "hc_ct_5d": hc_ct_5d, "hc_ea_5d": hc_ea_5d,
        "ir_surv_30d": ir_surv_30d, "ir_surv_90d": ir_surv_90d,
        "reg_30d_cnt": reg_30d_cnt, "tox_180d_cnt": tox_180d_cnt,
        "pre_amp_ge50_30d": pre_amp_ge50_30d,
        "lhb_surf_5d": lhb_surf_5d, "lhb_mem_1y": lhb_mem_1y,
        "zt20_1y": zt20_1y, "zt20_2y": zt20_2y, "mon20_1y": mon20_1y,
    }
    with open(cpath, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[NameConsensus Ctx Done] Built in {time.time() - t0:.1f}s.", flush=True)
    return out


def get_pit_stock_name(nc_ctx: dict[str, Any], ti: int, j: int, fallback: str = "") -> tuple[str, int]:
    """Return (pit_stock_name, renamed_in_90d) strictly at (ti, j)."""
    tl = nc_ctx["name_tl"].get(j)
    if not tl:
        return fallback, 0
    tis, nms = tl
    pos = int(np.searchsorted(tis, ti, side="right")) - 1
    if pos < 0:
        return nms[0], 0
    cur_nm = nms[pos]
    cur_clean = _clean_name_base(cur_nm)
    renamed = 0
    for k in range(pos - 1, -1, -1):
        if ti - int(tis[k]) > 90:
            break
        if _clean_name_base(nms[k]) != cur_clean:
            renamed = 1
            break
    return cur_nm, renamed


def enrich_name_consensus(df: pd.DataFrame, d: dict[str, Any], nc_ctx: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Attach 70 strictly PIT name/board/memory/cross-strategy consensus features to df."""
    n = len(df)
    sig_ti = df["sig_ti"].to_numpy(dtype=np.int32)
    jj = df["j"].to_numpy(dtype=np.int32)
    codes = df["code"].astype(str).to_numpy()
    themes = df["theme"].astype(str).to_numpy()
    lag_ti = np.maximum(0, sig_ti - 1)
    lag6_ti = np.maximum(0, sig_ti - 6)

    pit_names = [""] * n
    renamed_90 = np.zeros(n, dtype=np.float32)
    csrc_prefixes = [""] * n
    csrc_evs = nc_ctx["csrc_events"]
    for i in range(n):
        j_i, t_i = int(jj[i]), int(sig_ti[i])
        nm_s, ren = get_pit_stock_name(nc_ctx, t_i, j_i, fallback="")
        pit_names[i] = nm_s
        renamed_90[i] = float(ren)
        cev = csrc_evs.get(j_i)
        if cev is not None:
            pos = int(np.searchsorted(cev[0], t_i, side="right")) - 1
            if pos >= 0:
                csrc_prefixes[i] = cev[1][pos]

    cols: dict[str, np.ndarray] = {}

    def add(name: str, arr: Any) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        a = np.where(np.isfinite(a), a, 0.0).astype(np.float32)
        cols[name] = a
        return a

    # --- N1: Board / Code / Price Identity (18) ---
    is_300 = np.array([c.startswith("300") for c in codes], dtype=np.float32)
    is_301 = np.array([c.startswith("301") for c in codes], dtype=np.float32)
    is_688 = np.array([c.startswith(("688", "689")) for c in codes], dtype=np.float32)
    star_unprof = is_688 * (1.0 - df["d4_pe_profitable"].to_numpy(dtype=np.float32))
    lucky_689 = np.array([c[-1] in ("6", "8", "9") for c in codes], dtype=np.float32)
    pair_seq = np.array([
        (c[-1] == c[-2]) or (int(c[-3]) + 1 == int(c[-2]) and int(c[-2]) + 1 == int(c[-1]))
        for c in codes
    ], dtype=np.float32)
    px = df["d4_close_raw"].to_numpy(dtype=np.float32)
    dl = df["d4_days_listed"].to_numpy(dtype=np.float32)
    fmv = df["d4_fmv_yi"].to_numpy(dtype=np.float32)
    pos120 = df["d3_pos120"].to_numpy(dtype=np.float32)
    is_hard_th = np.array([th in HARD_TECH_THEMES for th in themes], dtype=np.float32)
    is_csrc_ht = np.array([cp in CSRC_HARDTECH_PREFIXES for cp in csrc_prefixes], dtype=np.float32)

    add("n1_is_chinext_300", is_300)
    add("n1_is_chinext_301", is_301)
    add("n1_is_star_688", is_688)
    add("n1_star_unprofitable", star_unprof)
    add("n1_code_lucky_689", lucky_689)
    add("n1_code_double_pair", pair_seq)
    add("n1_price_low_le15", px <= 15.0)
    add("n1_price_mid_15_45", (px > 15.0) & (px <= 45.0))
    add("n1_price_high_ge50", px >= 50.0)
    add("n1_price_penny_le8", px <= 8.0)
    add("n1_subnew_90d", (dl >= 20.0) & (dl <= 90.0))
    add("n1_subnew_250d", (dl >= 20.0) & (dl <= 250.0))
    add("n1_veteran_5y", dl >= 1200.0)
    add("n1_star_x_tech_theme", is_688 * is_hard_th)
    add("n1_301_x_lowpos", is_301 * (pos120 <= 0.40))
    add("n1_lowprice_x_smallmv", (px <= 15.0) * (fmv <= 30.0))
    add("n1_highprice_x_star", (px >= 40.0) * is_688)
    add("n1_csrc_hardtech_code", is_csrc_ht)

    # --- N2: PIT Stock Name Genes (26) ---
    clean_nms = [_clean_name_base(nm) for nm in pit_names]
    n_len = np.array([len(cn) for cn in clean_nms], dtype=np.float32)
    nm_ht = np.array([bool(RE_HARDTECH_ROOT.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_ai = np.array([bool(RE_AICHIP_ROOT.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_soil = np.array([bool(RE_TRAD_SOIL_ROOT.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_zhong = np.array([bool(RE_ZHONG_PREFIX.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_reg = np.array([bool(RE_REGION_PREFIX.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_num = np.array([bool(RE_NUM_ROOT.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_mys = np.array([bool(RE_MYSTIC_LUCKY.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_sh_sfx = np.array([bool(RE_SHARES_SFX.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_tk_sfx = np.array([bool(RE_TECH_SFX.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_en = np.array([bool(RE_EN_ALPHA.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_cm = np.array([bool(RE_COLOR_METAL.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_an = np.array([bool(RE_ANIMAL_BIO.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_inst = np.array([bool(RE_INSTITUTE.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_mat = np.array([bool(RE_MATERIAL.search(cn)) for cn in clean_nms], dtype=np.float32)
    nm_eq = np.array([bool(RE_EQUIP.search(cn)) for cn in clean_nms], dtype=np.float32)

    hits_th = np.zeros(n, dtype=np.float32)
    hits_zt_rsn = np.zeros(n, dtype=np.float32)
    same_drag_ch = np.zeros(n, dtype=np.float32)
    zt_w_day = nc_ctx["zt_words_day"]
    drag_ch_day = nc_ctx["zt_tape_drag_chars"]
    for i in range(n):
        cn = clean_nms[i]
        if not cn:
            continue
        rx_t = THEME_NAME_RX.get(themes[i])
        if rx_t and rx_t.search(cn):
            hits_th[i] = 1.0
        ti_i = int(sig_ti[i])
        wd_set = zt_w_day.get(ti_i) or zt_w_day.get(ti_i - 1)
        if wd_set and len(cn) >= 2:
            for idx_c in range(len(cn) - 1):
                if cn[idx_c : idx_c + 2] in wd_set:
                    hits_zt_rsn[i] = 1.0
                    break
        dc_set = drag_ch_day.get(ti_i) or drag_ch_day.get(ti_i - 1)
        if dc_set and (cn[0] in dc_set or cn[-1] in dc_set):
            same_drag_ch[i] = 1.0

    th_rk1 = df["d1_th_rk_r1"].to_numpy(dtype=np.float32)
    add("n2_name_len_3", n_len == 3)
    add("n2_name_len_4", n_len == 4)
    add("n2_name_len_2", n_len == 2)
    add("n2_name_recent_rename_90d", renamed_90)
    add("n2_name_hardtech_root", nm_ht)
    add("n2_name_ai_chip_root", nm_ai)
    add("n2_name_trad_soil_root", nm_soil)
    add("n2_name_zhong_prefix", nm_zhong)
    add("n2_name_region_prefix", nm_reg)
    add("n2_name_num_root", nm_num)
    add("n2_name_mystic_lucky", nm_mys)
    add("n2_name_shares_suffix", nm_sh_sfx)
    add("n2_name_tech_suffix", nm_tk_sfx)
    add("n2_name_hits_theme", hits_th)
    add("n2_name_hits_zt_reason", hits_zt_rsn)
    add("n2_name_same_first_char_dragon", same_drag_ch)
    add("n2_name_tech_x_hardtheme", nm_ht * is_hard_th)
    add("n2_name_soil_x_hardtheme", nm_soil * is_hard_th)
    add("n2_name_short3_x_smallmv", (n_len == 3) * (fmv <= 35.0))
    add("n2_name_mystic_x_hot", nm_mys * (th_rk1 >= 0.80))
    add("n2_name_en_alpha", nm_en)
    add("n2_name_color_metal", nm_cm)
    add("n2_name_animal_bio", nm_an)
    add("n2_name_research_institute", nm_inst)
    add("n2_name_new_material_bio", nm_mat)
    add("n2_name_equip_precision", nm_eq)

    # --- N3: Old-Monster Memory vs Trap & Historical Reason Match (8) ---
    zt20_1y = nc_ctx["zt20_1y"][lag6_ti, jj].astype(np.float32)
    zt20_2y = nc_ctx["zt20_2y"][lag6_ti, jj].astype(np.float32)
    mon20_1y = nc_ctx["mon20_1y"][lag6_ti, jj].astype(np.float32)
    zt60 = df["d3_zt_cnt_60d"].to_numpy(dtype=np.float32)
    zt_250 = df["d3_zt_cnt_250d"].to_numpy(dtype=np.float32)
    lhb_1y = nc_ctx["lhb_mem_1y"][lag_ti, jj].astype(np.float32)

    hist_match_today = np.zeros(n, dtype=np.float32)
    pioneer_word = np.zeros(n, dtype=np.float32)
    hist_rsns = nc_ctx["zt_hist_reasons_by_j"]
    p_tis = nc_ctx["pioneer_tis"]
    from e3v3_themes import CANONICAL_THEMES
    th_rx_map = {th: re.compile(cfg["rx"], re.IGNORECASE) for th, cfg in CANONICAL_THEMES.items()}
    for i in range(n):
        j_i, t_i = int(jj[i]), int(sig_ti[i])
        hrs = hist_rsns.get(j_i)
        if hrs:
            rx_t = th_rx_map.get(themes[i])
            for t_h, txt_h in hrs:
                if t_h < t_i - 5:
                    if rx_t and rx_t.search(txt_h):
                        hist_match_today[i] = 1.0
                    if t_i - 60 <= t_h <= t_i - 1 and pioneer_word[i] == 0.0:
                        for m in PIONEER_TERM_RE.finditer(txt_h):
                            arr_t = p_tis.get(m.group(1))
                            if arr_t is not None:
                                cnt_p = int(np.searchsorted(arr_t, t_i, side="right")) - int(np.searchsorted(arr_t, max(0, t_i - 30), side="left"))
                                if 1 <= cnt_p <= 3:
                                    pioneer_word[i] = 1.0
                                    break
        if pioneer_word[i] == 0.0 and clean_nms[i]:
            for m in PIONEER_TERM_RE.finditer(clean_nms[i]):
                arr_t = p_tis.get(m.group(1))
                if arr_t is not None:
                    cnt_p = int(np.searchsorted(arr_t, t_i, side="right")) - int(np.searchsorted(arr_t, max(0, t_i - 30), side="left"))
                    if 1 <= cnt_p <= 3:
                        pioneer_word[i] = 1.0
                        break

    add("n3_hist_20cm_zt_1y", zt20_1y)
    add("n3_hist_20cm_zt_2y", zt20_2y)
    add("n3_hist_big_monster_1y", mon20_1y)
    add("n3_hist_fresh_virgin_60d", zt60 == 0.0)
    add("n3_hist_fresh_virgin_1y", zt_250 == 0.0)
    add("n3_hist_old_face_recent_trap", (zt60 >= 2.0) & (pos120 > 0.55))
    add("n3_hist_zt_reason_match_today", hist_match_today)
    add("n3_name_lhb_memory_1y", lhb_1y)

    # --- N4: Pre-Strategy Consensus Transplants & 20cm Fusion (18) ---
    hc_ma = nc_ctx["hc_ma_5d"][sig_ti, jj].astype(np.float32)
    hc_ct = nc_ctx["hc_ct_5d"][sig_ti, jj].astype(np.float32)
    hc_ea = nc_ctx["hc_ea_5d"][sig_ti, jj].astype(np.float32)
    ir_30 = nc_ctx["ir_surv_30d"][sig_ti, jj].astype(np.float32)
    ir_90 = nc_ctx["ir_surv_90d"][sig_ti, jj].astype(np.float32)
    reg_30 = nc_ctx["reg_30d_cnt"][sig_ti, jj].astype(np.float32)
    tox_180 = nc_ctx["tox_180d_cnt"][sig_ti, jj].astype(np.float32)
    amp_50 = nc_ctx["pre_amp_ge50_30d"][sig_ti, jj].astype(np.float32)
    surf_5 = nc_ctx["lhb_surf_5d"][lag_ti, jj].astype(np.float32)
    is_out_cs = np.array([cp in CSRC_PURE_OUTSIDER_PREFIXES for cp in csrc_prefixes], dtype=np.float32)
    pure_outsider_causal = is_out_cs * is_hard_th * (1.0 - np.maximum(hc_ma, hc_ct))

    lock_p = df["d10_lock_pct"].to_numpy(dtype=np.float32)
    rfm = df["d10_real_fmv_yi"].to_numpy(dtype=np.float32)
    rturn = df["d10_real_turn_pct"].to_numpy(dtype=np.float32)
    dist30 = df["d10_dist_3d30"].to_numpy(dtype=np.float32)
    dist100 = df["d10_dist_10d100"].to_numpy(dtype=np.float32)
    sh20 = df["d1_th_20cm_share"].to_numpy(dtype=np.float32)
    pre_pos30 = df["d12_pos_preann_30d"].to_numpy(dtype=np.float32)

    add("n4_v16_pure_outsider_causal", pure_outsider_causal)
    add("n4_pioneer_word", pioneer_word)
    add("n4_double_track_lock_or_rfm45", (lock_p >= 45.0) | (rfm >= 45.0))
    add("n4_real_turn_sweet", (rturn >= 2.5) & (rturn <= 18.0))
    add("n4_real_turn_high_risk", rturn >= 25.0)
    add("n4_ir_qa_pos_30d", ir_30 > 0)
    add("n4_ir_qa_pos_90d", ir_90 > 0)
    add("n4_hc_ma_5d", hc_ma)
    add("n4_hc_contract_5d", hc_ct)
    add("n4_hc_earn_5d", hc_ea)
    add("n4_hc_preann_high_growth", amp_50)
    add("n4_hc_earn_x_hot", np.maximum(hc_ea, pre_pos30) * (th_rk1 >= 0.70) * (pos120 <= 0.65))
    add("n4_reg_notice_30d_cnt", reg_30)
    add("n4_tox_notice_180d_cnt", tox_180)
    add("n4_lhb_youzi_net_join", df["d10_qu_no_lhasa"].to_numpy(dtype=np.float32) * (df["d7_yz_cnt_10d"].to_numpy(dtype=np.float32) >= 2.0))
    add("n4_lhb_oneday_surf_trap", (surf_5 > 0) | (df["d10_lhb_lhasa_ratio"].to_numpy(dtype=np.float32) >= 0.40))
    add("n4_dist_3d30_safe", (dist30 >= 0.15) & (dist100 >= 0.55))
    add("n4_th_20cm_sweet_1_35", (sh20 > 0.001) & (sh20 <= 0.35))

    new_df = pd.DataFrame(cols, index=df.index)
    out = pd.concat([df, new_df], axis=1)
    return out, list(cols.keys())
