#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_policy_us_lib.py — Strictly Causal & Sector-Aligned Policy + US Overnight Mapping Atoms.

Fixes ALL legacy Wave 7A policy bugs:
  1. Drops all pre-2021 events (zero ti=0 historical stacking bug).
  2. Enforces strict domain parsing on `named_sectors_joined`: e.g. 现代服务业/新型消费
     maps ONLY to CONS_SERVICE_RE, NEVER to SEMI or AI_OPTICAL.
  3. Explicitly strips `(利空)` / negative regulation mentions from positive sector pulses.
  4. Aligns US overnight returns strictly `us_dt < A_date` (zero timezone lookahead).
Zero yfinance (D12).
"""
from __future__ import annotations

import bisect
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

from w8_common import MASTER_EVENTS_PQ, POL_SW2_MAP, POLICY_DOMAINS, US_DB

assert "yfinance" not in sys.modules, "D12 VIOLATION"

# Exact token-to-domain rules for policy `named_sectors_joined`
DOMAIN_TOKEN_RULES: dict[str, tuple[str, ...]] = {
    "SEMI": ("半导体", "芯片", "集成电路", "存储", "光刻", "硅片", "晶圆", "先进封装", "Chiplet", "电子化学品"),
    "AI_OPTICAL": ("算力", "光模块", "光通信", "CPO", "人工智能", "大模型", "AI", "信创", "软件", "数据要素", "云计算", "量子", "6G", "互联网平台", "游戏传媒"),
    "ROBOT_IND": ("人形机器人", "具身智能", "机器人", "工业互联网", "先进制造", "高端装备", "高端制造", "设备更新", "工业母机", "自动化"),
    "AERO_LOWALT": ("商业航天", "低空经济", "卫星", "军工", "航空", "航天", "大飞机"),
    "BROKER_FINTECH": ("券商", "证券", "金融科技", "互金", "多元金融", "互联网金融", "非银", "财富管理", "创投", "投行"),
    "NEV_BATTERY": ("新能源", "光伏", "锂电", "电池", "储能", "风电", "电网", "碳中和", "碳达峰", "绿色低碳", "特高压", "充电桩", "核电"),
    "PHARMA_BIO": ("医药", "生物医药", "创新药", "生物制造", "医疗", "医美", "CXO", "脑机接口"),
    "SOE_INFRA_RES": ("央企", "国企", "中特估", "中字头", "破净", "银行", "红利", "高股息", "基建", "钢铁", "煤炭", "石油", "有色", "化工", "大宗商品"),
    "CONS_SERVICE_RE": ("现代服务业", "新型消费", "消费", "首发经济", "房地产", "地产", "保交楼", "保障性", "白酒", "家电", "文旅", "旅游", "教培", "餐饮", "零售", "物业"),
    "MA_RESTRUCT": ("并购重组", "吸收合并", "控制权变更", "化债", "并购"),
    "BROAD_TECH": ("硬科技", "新质生产力", "科技创新", "专精特新", "科技板块", "科技龙头", "科技自立自强", "科创成长", "未来产业", "瞪羚", "独角兽"),
}

NEG_TOKEN_RE = re.compile(r"利空|风险|警示|问题股|造假|违规|立案|退市|ST|壳|微盘|过度炒作|高频|量化.*约束|高估值|核查|严监管")
TOP_AUTH = frozenset({
    "POLITBURO", "CENTRAL_FIN_CONF", "CENTRAL_ECON_CONF", "FSDC_VICE_PREMIER",
    "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "PBOC_HARD_TOOL",
    "HUIJIN_NATIONAL_TEAM", "JOINT_MINISTRY_SCIO",
})


def parse_policy_domains(named_sectors: str, title: str, tech_sup: float, ma_sup: float, brk_sup: float) -> set[str]:
    """Strictly parse policy event domains from `named_sectors_joined` (never cross-contaminating!)."""
    out: set[str] = set()
    raw_txt = str(named_sectors or "").strip()
    tokens = [t.strip() for t in re.split(r"[,，;；、]+", raw_txt) if t.strip()]
    for tok in tokens:
        if NEG_TOKEN_RE.search(tok):
            continue
        for dom, kws in DOMAIN_TOKEN_RULES.items():
            if any(kw in tok for kw in kws):
                out.add(dom)
    # Fallback to title keywords ONLY if named_sectors yielded nothing AND it's supportive
    if not out and (tech_sup > 0 or ma_sup > 0 or brk_sup > 0) and not NEG_TOKEN_RE.search(str(title or "")):
        tl = str(title or "")
        for dom, kws in DOMAIN_TOKEN_RULES.items():
            if dom != "BROAD_TECH" and any(kw in tl for kw in kws):
                out.add(dom)
    if brk_sup >= 1:
        out.add("BROKER_FINTECH")
    if ma_sup >= 1:
        out.add("MA_RESTRUCT")
    return out


def classify_stock_domains(sw2: str, sub_id: str, kpl_plate: str) -> set[str]:
    """Determine which policy domains a stock physically belongs to via PIT SW2 + SUB_THEME + KPL."""
    doms: set[str] = set()
    s2 = str(sw2 or "")
    for dom, sw_tup in POL_SW2_MAP.items():
        if s2 in sw_tup:
            doms.add(dom)
    txt = f"{sub_id or ''} {kpl_plate or ''}"
    for dom, kws in DOMAIN_TOKEN_RULES.items():
        if dom in ("BROAD_TECH", "MA_RESTRUCT"):
            continue
        if any(kw in txt for kw in kws):
            doms.add(dom)
    if ("SEMI" in txt) or ("CHIP" in txt) or ("IC_" in txt) or ("MEMORY" in txt) or ("PCB" in txt):
        doms.add("SEMI")
    if ("OPTICAL" in txt) or ("CPO" in txt) or ("COMPUTE" in txt) or ("AI_" in txt) or ("LIQUID_COOL" in txt):
        doms.add("AI_OPTICAL")
    if ("ROBOT" in txt) or ("AUTOMATION" in txt):
        doms.add("ROBOT_IND")
    if ("SPACE" in txt) or ("LOW_ALTITUDE" in txt) or ("EVTOL" in txt) or ("DEFENSE" in txt):
        doms.add("AERO_LOWALT")
    if any(d in doms for d in ("SEMI", "AI_OPTICAL", "ROBOT_IND", "AERO_LOWALT")):
        doms.add("BROAD_TECH")
    if any(k in txt for k in ("并购", "重组", "化债", "实控人")):
        doms.add("MA_RESTRUCT")
    return doms


def load_strict_policy_ctx(cal: np.ndarray, cutoff: str) -> dict[str, Any]:
    """Load strictly causal >=2021-01-01 & <=cutoff policy matrices."""
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    T = len(cal_l)
    me = pd.read_parquet(MASTER_EVENTS_PQ)
    causal_cols = [c for c in me.columns if not any(k in c for k in ("ret_", "fwd", "subseq", "min_policy", "has_policy_within", "pos_cluster", "entry_"))]
    me = me[causal_cols].copy()
    me["ev_d"] = me["event_date"].astype(str).str[:10]
    # FIX ti=0 BUG: physically exclude pre-2021 historical events!
    me = me[(me["ev_d"] >= cal_l[0]) & (me["ev_d"] <= cutoff)].copy()

    rescue_1d = np.zeros(T, dtype=np.float32)
    liq_1d = np.zeros(T, dtype=np.float32)
    tech_1d = np.zeros(T, dtype=np.float32)
    crack_1d = np.zeros(T, dtype=np.float32)
    top_auth_1d = np.zeros(T, dtype=np.float32)
    dom_1d = {d: np.zeros(T, dtype=np.float32) for d in POLICY_DOMAINS}

    for r in me.itertuples(index=False):
        ed = str(r.ev_d)
        slot = str(getattr(r, "release_slot", "AMC"))
        td = str(getattr(r, "tradable_date", ""))[:10]
        pub_d = ed if slot in ("BMO", "INTRADAY") else (td if (td and td != "PENDING_NEXT_OPEN") else ed)
        if pub_d < cal_l[0] or pub_d > cutoff:
            continue
        ti = bisect.bisect_left(cal_l, pub_d)
        if not (0 <= ti < T):
            continue

        auth_wt = 1.5 if str(getattr(r, "authority_level", "")) in TOP_AUTH else 1.0
        jm_wt = 1.3 if bool(getattr(r, "is_joint_ministry", False)) else 1.0
        wt = auth_wt * jm_wt
        r_sig = float(getattr(r, "market_rescue_signal", 0) or 0)
        l_sig = float(getattr(r, "liquidity_long_term_capital", 0) or 0)
        t_sig = float(getattr(r, "tech_innovation_support", 0) or 0)
        m_sig = float(getattr(r, "ma_restructuring_support", 0) or 0)
        b_sig = float(getattr(r, "brokerage_investment_bank", 0) or 0)
        c_sig = float(getattr(r, "speculation_fraud_crackdown", 0) or 0)

        rescue_1d[ti] += max(0.0, r_sig) * wt
        liq_1d[ti] += max(0.0, l_sig) * wt
        tech_1d[ti] += max(0.0, t_sig) * wt
        crack_1d[ti] += max(0.0, c_sig) * wt
        if auth_wt > 1.2 and (r_sig > 0 or l_sig > 0 or t_sig > 0):
            top_auth_1d[ti] += wt

        doms = parse_policy_domains(
            getattr(r, "named_sectors_joined", ""),
            getattr(r, "title_or_occasion", ""),
            t_sig, m_sig, b_sig,
        )
        # Strength of positive policy push (never allow crackdown-only events to give positive pulse!)
        pos_mag = max(0.0, r_sig) * 0.6 + max(0.0, l_sig) * 0.4 + max(0.0, t_sig) * 0.8 + max(0.0, m_sig) * 0.7 + max(0.0, b_sig) * 0.8
        if pos_mag <= 0.0 and c_sig == 0:
            pos_mag = 0.8
        elif r_sig < 0 and c_sig >= 1:
            pos_mag = 0.0
        for d in doms:
            if d in dom_1d and pos_mag > 0:
                dom_1d[d][ti] += float(wt * min(pos_mag, 2.5))

    def _rsum(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
        hi = np.arange(1, T + 1)
        lo = np.maximum(0, hi - w)
        return (cs[hi] - cs[lo]).astype(np.float32)

    out: dict[str, Any] = {
        "dates": np.array(cal_l, dtype="<U10"),
        "rescue_1d": rescue_1d,
        "rescue_5d": _rsum(rescue_1d, 5),
        "rescue_10d": _rsum(rescue_1d, 10),
        "liq_5d": _rsum(liq_1d, 5),
        "tech_5d": _rsum(tech_1d, 5),
        "crack_5d": _rsum(crack_1d, 5),
        "crack_10d": _rsum(crack_1d, 10),
        "top_auth_5d": _rsum(top_auth_1d, 5),
        "top_auth_10d": _rsum(top_auth_1d, 10),
        "dom_5d": {d: _rsum(v, 5) for d, v in dom_1d.items()},
        "dom_10d": {d: _rsum(v, 10) for d, v in dom_1d.items()},
        "dom_15d": {d: _rsum(v, 15) for d, v in dom_1d.items()},
    }
    return out


# 8 Physical US Overnight Chains (0..7)
US_CHAINS = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],           # AI Compute / Optical / Cooling
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU", "SMH", "SOXX"],            # Semiconductors / Memory / Equip
    2: ["ETN", "PWR", "EME", "FIX", "GEV", "ROBO"],                      # Power Grid / Industrial Auto / Robot
    3: ["TSLA", "ENPH", "FSLR", "LIT", "TAN"],                           # EV / Lithium / Solar / Storage
    4: ["AAPL"],                                                         # Consumer Electronics / Apple Chain
    5: ["LLY", "NVO", "VRTX", "REGN", "XLV", "IBB"],                     # Pharma / Biotech / MedTech
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX", "COPX", "XLE", "GC_F", "HG_F", "CL_F"],  # Metals / Energy / Chem
    7: ["LMT", "RTX", "ITA", "PPA"],                                     # Defense / Aerospace
}


def map_sw2_to_us_cid(sw2: str, sub_id: str = "", kpl_plate: str = "") -> int:
    s2 = str(sw2 or "")
    if s2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"):
        return 0
    if s2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"):
        return 1
    if s2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"):
        return 2
    if s2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"):
        return 3
    if s2 in ("消费电子", "光学光电子"):
        return 4
    if s2 in ("化学制药", "生物制品", "医疗服务", "医疗器械", "中药Ⅱ"):
        return 5
    if s2 in ("工业金属", "小金属", "能源金属", "贵金属", "油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采", "化学原料", "农化制品"):
        return 6
    if s2 in ("航空装备Ⅱ", "航天装备Ⅱ", "军工电子Ⅱ", "航海装备Ⅱ"):
        return 7
    txt = f"{sub_id} {kpl_plate}"
    if any(k in txt for k in ("算力", "光模块", "光通信", "CPO", "液冷", "AI", "人工智能", "大模型", "服务器")):
        return 0
    if any(k in txt for k in ("芯片", "半导体", "存储", "光刻", "PCB")):
        return 1
    if any(k in txt for k in ("机器人", "电网", "特高压", "自动化", "电力")):
        return 2
    if any(k in txt for k in ("锂电池", "固态电池", "储能", "光伏", "新能源车", "无人驾驶")):
        return 3
    if any(k in txt for k in ("消费电子", "苹果", "果链", "AR", "VR")):
        return 4
    if any(k in txt for k in ("医药", "创新药", "医疗", "CXO")):
        return 5
    if any(k in txt for k in ("黄金", "有色", "稀土", "铜", "油气", "煤炭", "化工")):
        return 6
    if any(k in txt for k in ("商业航天", "低空", "军工", "卫星", "航空")):
        return 7
    return -1


def load_us_chain_ctx(cal: np.ndarray, cutoff: str) -> dict[str, Any]:
    """Load US overnight chain returns aligned strictly `us_dt < A_date` (zero lookahead)."""
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    T = len(cal_l)
    eq_tks = sorted({t for c, lst in US_CHAINS.items() for t in lst if t not in ("SMH", "SOXX", "ROBO", "LIT", "TAN", "XLV", "IBB", "COPX", "XLE", "ITA", "PPA", "GC_F", "HG_F", "CL_F")})
    us = pd.read_parquet(
        US_DB / "all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", eq_tks), ("date", ">=", pd.Timestamp("2020-01-01")), ("date", "<=", pd.Timestamp(cutoff))],
    )
    us["us_dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    frames = [us[us["us_dt"] <= cutoff][["us_dt", "ticker", "adj_close"]]]
    del us

    aux_files = [
        ("benchmarks", ["SPY", "QQQ"]),
        ("commodities", ["GC_F", "HG_F", "CL_F"]),
        ("sectors", ["SMH", "SOXX", "ROBO", "LIT", "TAN", "XLV", "IBB", "COPX", "XLE", "ITA", "PPA"]),
    ]
    for folder, tlist in aux_files:
        for tk in tlist:
            p = US_DB / folder / f"{tk}.parquet"
            if not p.exists():
                continue
            b = pd.read_parquet(p).reset_index()
            dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
            sdt = pd.to_datetime(b[dc])
            if isinstance(sdt.dtype, pd.DatetimeTZDtype):
                sdt = sdt.dt.tz_localize(None)
            b["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
            b = b[(b["us_dt"] >= "2020-01-01") & (b["us_dt"] <= cutoff)].copy()
            pxc = "adj_close" if "adj_close" in b.columns else "close"
            b["ticker"] = tk
            frames.append(b[["us_dt", "ticker", pxc]].rename(columns={pxc: "adj_close"}))

    df = pd.concat(frames, ignore_index=True).sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    g = df.groupby("ticker", sort=False)
    ac = df["adj_close"].astype(np.float64)
    df["r1"] = ac / g["adj_close"].shift(1) - 1.0
    df["r5"] = ac / g["adj_close"].shift(5) - 1.0
    df["r20"] = ac / g["adj_close"].shift(20) - 1.0
    df["r60"] = ac / g["adj_close"].shift(60) - 1.0

    # Strict causality: A-share day T knows US market closes up to T - 1 calendar day
    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(cal_l) - pd.Timedelta(days=1)})
    aligned = {}
    for tk, sub in df.groupby("ticker", sort=False):
        sub = sub.sort_values("us_dt").copy()
        sub["us_ts"] = pd.to_datetime(sub["us_dt"])
        m = pd.merge_asof(cal_df, sub[["us_ts", "r1", "r5", "r20", "r60"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
        aligned[tk] = {k: m[k].to_numpy(np.float32) for k in ("r1", "r5", "r20", "r60")}

    spy = aligned["SPY"]
    qqq = aligned["QQQ"]
    out = {
        "spy_r1": spy["r1"], "spy_r5": spy["r5"], "spy_r20": spy["r20"],
        "qqq_r1": qqq["r1"], "qqq_r5": qqq["r5"], "qqq_r20": qqq["r20"],
    }
    for k in ("r1", "r5", "r20", "r60", "ex20", "ex60"):
        out[k] = np.full((T, 8), np.nan, dtype=np.float32)
    for cid, mbs in US_CHAINS.items():
        with np.errstate(all="ignore"):
            for k in ("r1", "r5", "r20", "r60"):
                out[k][:, cid] = np.nanmean([aligned[t][k] for t in mbs if t in aligned], axis=0)
        out["ex20"][:, cid] = out["r20"][:, cid] - spy["r20"]
        out["ex60"][:, cid] = out["r60"][:, cid] - spy["r60"]
    return out
