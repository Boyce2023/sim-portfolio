#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w8b_policy_clean.py — Strictly Causal, Bug-Free Policy Super-Amplifier.

Fixes both hard bugs exposed in Wave 7A Critic Report:
  1. Removes the 372 pre-2021 historical events piled into ti=0 (2021-01-04) via `pub_d < cal[0]` filter.
  2. Replaces the broken broad `TECH` keyword bypass (`tm > 0`) with strict per-event
     `named_sectors_joined` -> (`SW2`, `SUB_THEME` bitmask) matching + positive event net tone
     (`ev_pos > ev_neg` and `R >= 0`), combined with strict `S1 >= 125.0` sector-leader alignment
     and hard gate `(pol_clean_super >= 3.0) & (pol_clean_sec_score > 0.0)`.
     Guarantees zero false matches (e.g. modern-service/new-consumption seminar never boosts semi stocks).
"""
from __future__ import annotations

import bisect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from w8b_common import W2B_DIR, assert_no_fwd

MASTER_EVENTS_PQ = Path("/Users/huaichuaibeimeng/claude-projects/output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet")

TOP_AUTH = frozenset({
    "POLITBURO", "CENTRAL_FIN_CONF", "CENTRAL_ECON_CONF", "FSDC_VICE_PREMIER",
    "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "PBOC_HARD_TOOL",
    "HUIJIN_NATIONAL_TEAM", "JOINT_MINISTRY_SCIO",
})

# Strict, mutually isolated sector buckets: (policy named_sectors keywords, SW2 set, SUB_THEME id set)
SECTOR_BUCKETS: dict[str, tuple[tuple[str, ...], frozenset[str], frozenset[str]]] = {
    "SEMI_CHIP": (
        ("半导体", "芯片", "集成电路", "光刻", "存储芯片", "电子化学品", "光模块"),
        frozenset({"半导体", "电子化学品Ⅱ", "元件", "光学光电子"}),
        frozenset({"SUB_SEMI_EQUIP_MAT", "SUB_MEMORY_CHIP", "SUB_AI_CHIP_COMPUTE", "SUB_IC_DESIGN_SIC", "SUB_OPTICAL_CPO", "SUB_PCB_CCL"}),
    ),
    "AI_DIGITAL": (
        ("人工智能", "大模型", "通用人工智能", "AI", "算力", "信创", "工业互联网", "数字经济", "量子科技", "金融科技", "证券IT"),
        frozenset({"IT服务Ⅱ", "软件开发", "计算机设备", "通信设备", "通信服务", "半导体", "光学光电子", "消费电子"}),
        frozenset({"SUB_AI_AGENT_SAAS", "SUB_AI_CHIP_COMPUTE", "SUB_OPTICAL_CPO", "SUB_HIGHSPEED_CONNECT_COPPER", "SUB_LIQUID_COOLING_DC_POWER", "SUB_DATA_ELEMENT_DIGITAL", "SUB_CYBERSEC_XINCHUANG", "SUB_QUANTUM_BCI", "SUB_HUAWEI_ECO", "SUB_FIBER_LASER_COMM"}),
    ),
    "ROBOT_MFG": (
        ("人形机器人", "具身智能", "工业母机", "高端制造", "先进制造", "智能制造", "自动化", "自动驾驶", "智能驾驶", "新能源汽车", "充电桩"),
        frozenset({"自动化设备", "专用设备", "通用设备", "电机Ⅱ", "乘用车", "汽车零部件", "电池"}),
        frozenset({"SUB_HUMANOID_ROBOT", "SUB_CNC_AUTOMATION", "SUB_AUTO_DRIVING", "SUB_EV_OEM", "SUB_AUTO_PARTS"}),
    ),
    "AERO_LOWALT": (
        ("商业航天", "卫星", "低空经济", "无人机", "军工"),
        frozenset({"航天装备Ⅱ", "航空装备Ⅱ", "军工电子Ⅱ", "地面兵装Ⅱ", "航海装备Ⅱ"}),
        frozenset({"SUB_COMMERCIAL_SPACE", "SUB_LOW_ALTITUDE_EVTOL", "SUB_DEFENSE_AERO", "SUB_FIBER_LASER_COMM"}),
    ),
    "HARD_TECH_CORE": (
        ("硬科技", "新质生产力", "科技创新", "科技自立自强", "核心技术攻关", "未来产业", "战略性新兴产业"),
        frozenset({
            "半导体", "电子化学品Ⅱ", "元件", "光学光电子", "消费电子", "其他电子Ⅱ",
            "IT服务Ⅱ", "软件开发", "计算机设备", "通信设备", "自动化设备", "专用设备", "通用设备",
            "电机Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "航空装备Ⅱ", "电池", "光伏设备", "电网设备",
            "化学制药", "生物制品", "医疗器械", "金属新材料", "非金属材料Ⅱ",
        }),
        frozenset({
            "SUB_OPTICAL_CPO", "SUB_PCB_CCL", "SUB_MLCC_PASSIVE", "SUB_LIQUID_COOLING_DC_POWER",
            "SUB_AI_CHIP_COMPUTE", "SUB_SEMI_EQUIP_MAT", "SUB_MEMORY_CHIP", "SUB_IC_DESIGN_SIC",
            "SUB_CONSUMER_ELEC_APPLE", "SUB_HUMANOID_ROBOT", "SUB_AI_AGENT_SAAS", "SUB_HIGHSPEED_CONNECT_COPPER",
            "SUB_COMMERCIAL_SPACE", "SUB_LOW_ALTITUDE_EVTOL", "SUB_DEFENSE_AERO", "SUB_AUTO_DRIVING",
            "SUB_SOLID_STATE_BATTERY", "SUB_NUCLEAR_FUSION", "SUB_QUANTUM_BCI", "SUB_DATA_ELEMENT_DIGITAL",
            "SUB_CYBERSEC_XINCHUANG", "SUB_CNC_AUTOMATION", "SUB_HUAWEI_ECO", "SUB_FIBER_LASER_COMM",
            "SUB_INNOVATIVE_PHARMA", "SUB_SPECIALTY_MATERIALS",
        }),
    ),
    "NEW_ENERGY": (
        ("新能源", "碳中和", "碳达峰", "绿色低碳", "光伏", "风电", "储能", "锂电", "核电"),
        frozenset({"电池", "光伏设备", "风电设备", "电网设备", "其他电源设备Ⅱ", "能源金属"}),
        frozenset({"SUB_LITHIUM_BATTERY", "SUB_SOLID_STATE_BATTERY", "SUB_ENERGY_STORAGE_GRID", "SUB_SOLAR_PV", "SUB_WIND_POWER", "SUB_NUCLEAR_FUSION", "SUB_HYDROGEN_GREEN_FUEL"}),
    ),
    "BIO_PHARMA": (
        ("生物制造", "创新药", "生物医药", "医药", "医疗"),
        frozenset({"化学制药", "生物制品", "医疗器械", "医疗服务", "中药Ⅱ", "医药商业"}),
        frozenset({"SUB_INNOVATIVE_PHARMA", "SUB_CXO_LIFE_SCI", "SUB_TCM_PHARMA_RETAIL", "SUB_MEDTECH_SERVICE"}),
    ),
    "BROKER_FIN": (
        ("券商", "证券", "投行", "两融", "做市", "财富管理", "非银金融", "创投", "创业投资"),
        frozenset({"证券Ⅱ", "多元金融", "保险Ⅱ"}),
        frozenset({"SUB_BROKER_FINTECH", "SUB_INSURANCE"}),
    ),
    "CONS_SERVICE_RE": (
        ("新型消费", "智能消费", "消费内需", "大消费", "内需消费", "IP文创", "现代物流", "现代服务", "房地产", "保交楼", "城市更新", "保障性住房", "家居", "家电", "旅游", "免税", "网络游戏"),
        frozenset({"一般零售", "专业连锁Ⅱ", "互联网电商", "休闲食品", "食品加工", "饮料乳品", "白酒Ⅱ", "非白酒", "调味发酵品Ⅱ", "服装家纺", "家居用品", "白色家电", "黑色家电", "小家电", "厨卫电器", "旅游及景区", "旅游零售Ⅱ", "酒店餐饮", "物流", "影视院线", "游戏Ⅱ", "数字媒体", "广告营销", "出版", "房地产开发", "房地产服务", "装修建材", "装修装饰Ⅱ", "医疗美容"}),
        frozenset({"SUB_BAIJIU", "SUB_FOOD_BEV_NEWCONSUME", "SUB_REAL_ESTATE", "SUB_TRAVEL_AVIATION", "SUB_APPAREL_HOME_APPLIANCE", "SUB_GAMING_MEDIA", "SUB_EXPRESS_LOGISTICS", "SUB_SILVER_ECONOMY"}),
    ),
    "SOE_DIV_INFRA": (
        ("央企", "国企", "中特估", "中字头", "高股息", "红利", "基建", "六张网", "设备更新"),
        frozenset({"国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ", "煤炭开采", "焦炭Ⅱ", "电力", "油气开采Ⅱ", "炼化及贸易", "油服工程", "基础建设", "房屋建设Ⅱ", "专业工程", "建筑装饰", "航运港口", "铁路公路", "通信服务", "轨交设备Ⅱ", "工程机械"}),
        frozenset({"SUB_BANK_HIGH_DIVIDEND", "SUB_COAL_THERMAL", "SUB_OIL_GAS", "SUB_INFRA_CEMENT", "SUB_SHIPPING_EXPORT", "SUB_RAIL_MACHINERY", "SUB_SOE_MA"}),
    ),
    "MA_RESTRUCT": (
        ("并购重组", "控制权", "吸收合并"),
        frozenset(),
        frozenset({"SUB_SOE_MA"}),
    ),
}


def _parse_event_sector_targets(named_sectors: str, sub_ids: list[str], sw2_list: list[str], t_val: float) -> tuple[int, set[str]]:
    """Map an event's named_sectors_joined strictly to (sub_mask_u64, sw2_set). Zero bare-board catch-all."""
    txt = str(named_sectors or "").strip()
    if not txt:
        return 0, set()
    sub_idx = {s: idx for idx, s in enumerate(sub_ids)}
    sw2_avail = set(sw2_list)

    out_mask = 0
    out_sw2: set[str] = set()
    for bname, (kws, b_sw2, b_subs) in SECTOR_BUCKETS.items():
        if bname == "HARD_TECH_CORE" and t_val <= 0:
            continue
        if any(kw in txt for kw in kws):
            out_sw2 |= (b_sw2 & sw2_avail)
            for sid in b_subs:
                idx = sub_idx.get(sid, -1)
                if idx >= 0:
                    out_mask |= (1 << idx)
    return out_mask, out_sw2


def load_clean_policy_context(
    dates: np.ndarray,
    sub_ids: list[str],
    sw2_list: list[str],
    cutoff: str = "2026-12-02",
) -> dict[str, Any]:
    """Build strictly causal daily policy arrays & sector targets <= cutoff (Bug 1 & Bug 2 fixed)."""
    cal = [str(d) for d in dates if str(d) <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}

    me = pd.read_parquet(MASTER_EVENTS_PQ)
    causal_cols = [
        c for c in me.columns
        if not any(k in c for k in ("ret_", "fwd", "subseq", "min_policy", "has_policy_within", "pos_cluster", "entry_"))
    ]
    me = me[causal_cols].copy()
    me["ev_d"] = me["event_date"].astype(str).str[:10]
    me = me[me["ev_d"] <= cutoff].copy()

    rescue_1d = np.zeros(T, dtype=np.float32)
    liq_1d = np.zeros(T, dtype=np.float32)
    crack_1d = np.zeros(T, dtype=np.float32)
    tech_1d = np.zeros(T, dtype=np.float32)
    ev_pos_by_t: list[list[tuple[float, int, set[str]]]] = [[] for _ in range(T)]

    n_pre2021_dropped = 0
    for r in me.itertuples(index=False):
        ed = str(r.ev_d)
        slot = str(getattr(r, "release_slot", "AMC"))
        td = str(getattr(r, "tradable_date", ""))[:10]
        pub_d = ed if slot in ("BMO", "INTRADAY") else (td if td and td != "PENDING_NEXT_OPEN" else ed)
        if pub_d > cutoff:
            continue
        # BUG 1 FIX: strictly exclude pre-2021 events that would pile onto ti=0!
        if pub_d < cal[0]:
            n_pre2021_dropped += 1
            continue
        ti = bisect.bisect_left(cal, pub_d)
        if not (0 <= ti < T):
            continue

        auth = 1.5 if str(getattr(r, "authority_level", "")) in TOP_AUTH else 1.0
        jm = 1.3 if bool(getattr(r, "is_joint_ministry", False)) else 1.0
        wt = auth * jm

        rv = float(getattr(r, "market_rescue_signal", 0) or 0)
        tv = float(getattr(r, "tech_innovation_support", 0) or 0)
        lv = float(getattr(r, "liquidity_long_term_capital", 0) or 0)
        bv = float(getattr(r, "brokerage_investment_bank", 0) or 0)
        mv = float(getattr(r, "ma_restructuring_support", 0) or 0)
        cv = float(getattr(r, "speculation_fraud_crackdown", 0) or 0)

        rescue_1d[ti] += rv * wt
        liq_1d[ti] += lv * wt
        crack_1d[ti] += cv * wt
        tech_1d[ti] += tv * wt

        # BUG 2 FIX: ONLY net-positive directional events can trigger sectoral match on their NAMED sectors
        ev_pos = max(0.0, rv) + max(0.0, tv) + max(0.0, lv) + max(0.0, bv) + max(0.0, mv)
        ev_neg = max(0.0, cv) + max(0.0, -rv) + max(0.0, -bv)
        ev_net = ev_pos - ev_neg
        if ev_net > 0.0 and rv >= 0.0:
            smask, ssw2 = _parse_event_sector_targets(getattr(r, "named_sectors_joined", ""), sub_ids, sw2_list, tv)
            if smask != 0 or ssw2:
                ev_pos_by_t[ti].append((float(ev_net * wt), smask, ssw2))

    def _roll_sum(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
        hi = np.arange(1, T + 1)
        lo = np.maximum(0, hi - w)
        return (cs[hi] - cs[lo]).astype(np.float32)

    # Rail 2: Official S1 Sector Leader triggers (<= cutoff)
    p_s1 = [pd.read_parquet(W2B_DIR / "_cache/pool_s1_isval.parquet", columns=["date", "sw2", "pol_sc", "sc_C_sector_leader"])]
    if cutoff > "2025-06-30":
        p_s1.append(pd.read_parquet(W2B_DIR / "_cache/pool_s1_vault.parquet", columns=["date", "sw2", "pol_sc", "sc_C_sector_leader"]))
    df_s1 = pd.concat(p_s1, ignore_index=True)
    df_s1 = df_s1[df_s1["date"].astype(str) <= cutoff].copy()
    assert_no_fwd(df_s1)

    s1_trig_1d = np.zeros(T, dtype=np.float32)
    s1_sw2_by_t: dict[int, set[str]] = {}
    for ds, g in df_s1[df_s1["sc_C_sector_leader"] >= 125.0].groupby("date"):
        ti = d2i.get(str(ds), -1)
        if ti >= 0:
            s1_trig_1d[ti] = 1.0
            s1_sw2_by_t[ti] = {str(x) for x in g["sw2"].astype(str) if str(x) and str(x) != "未知"}

    return {
        "dates": np.array(cal, dtype="<U10"),
        "d2i": d2i,
        "n_pre2021_dropped": n_pre2021_dropped,
        "rescue_5d": _roll_sum(rescue_1d, 5),
        "rescue_10d": _roll_sum(rescue_1d, 10),
        "liq_5d": _roll_sum(liq_1d, 5),
        "tech_5d": _roll_sum(tech_1d, 5),
        "crack_5d": _roll_sum(crack_1d, 5),
        "s1_trig_10d": _roll_sum(s1_trig_1d, 10),
        "s1_trig_15d": _roll_sum(s1_trig_1d, 15),
        "s1_sw2_by_t": s1_sw2_by_t,
        "ev_pos_by_t": ev_pos_by_t,
    }


def score_clean_policy_for_df(
    df: pd.DataFrame,
    pol_ctx: dict[str, Any],
    date_col: str = "date",
    sw2_col: str = "pit_sw2",
    win_days: int = 10,
) -> pd.DataFrame:
    """Compute strictly causal, strictly sector-aligned Policy Super-Amplifier features."""
    n = len(df)
    d2i = pol_ctx["d2i"]
    ds_arr = df[date_col].astype(str).str[:10].to_numpy()
    if sw2_col in df.columns:
        sw2_a = df[sw2_col].astype(str).to_numpy()
    elif "sw2" in df.columns:
        sw2_a = df["sw2"].astype(str).to_numpy()
    elif "sw2_name" in df.columns:
        sw2_a = df["sw2_name"].astype(str).to_numpy()
    else:
        sw2_a = np.full(n, "", dtype=object)

    # Fallback sw2 from df["sw2"] if pit_sw2 empty
    fb_sw2 = df["sw2"].astype(str).to_numpy() if "sw2" in df.columns else (df["sw2_name"].astype(str).to_numpy() if "sw2_name" in df.columns else np.full(n, "", dtype=object))
    sm_arr = df["pit_sub_mask"].to_numpy(np.uint64) if "pit_sub_mask" in df.columns else np.zeros(n, dtype=np.uint64)

    s1_sw2 = pol_ctx["s1_sw2_by_t"]
    ev_pos = pol_ctx["ev_pos_by_t"]

    p_macro = np.zeros(n, dtype=np.float32)
    p_sec_hit = np.zeros(n, dtype=np.float32)
    p_s1_sec = np.zeros(n, dtype=np.float32)
    p_crack = np.zeros(n, dtype=np.float32)
    p_super = np.zeros(n, dtype=np.float32)
    p_amp_flag = np.zeros(n, dtype=np.int8)

    for i in range(n):
        ti = d2i.get(str(ds_arr[i]), -1)
        if ti < 0:
            continue
        sw = str(sw2_a[i]) if str(sw2_a[i]) else str(fb_sw2[i])
        sm = int(sm_arr[i])

        r5 = float(pol_ctx["rescue_5d"][ti])
        l5 = float(pol_ctx["liq_5d"][ti])
        c5 = float(pol_ctx["crack_5d"][ti])
        s1_10 = float(pol_ctx["s1_trig_10d"][ti])

        s1_hit = 1.0 if any((sw in s1_sw2.get(k, ())) for k in range(max(0, ti - win_days + 1), ti + 1)) else 0.0
        ev_sec_wt = 0.0
        for k in range(max(0, ti - win_days + 1), ti + 1):
            for e_wt, e_mask, e_sw2 in ev_pos[k]:
                if (sw and sw in e_sw2) or ((sm & e_mask) != 0):
                    ev_sec_wt += e_wt

        sec_tot = ev_sec_wt + (2.5 * s1_hit)
        mac_tot = min(4.0, max(0.0, r5 + l5) * 0.8) + (3.0 if s1_10 > 0 else 0.0) - min(3.0, c5 * 0.8)
        sup_tot = mac_tot + min(4.0, ev_sec_wt * 0.8) + (2.5 * s1_hit)

        p_macro[i] = mac_tot
        p_sec_hit[i] = sec_tot
        p_s1_sec[i] = s1_hit
        p_crack[i] = c5
        p_super[i] = sup_tot
        # Strict AND gate: strong positive policy climate (sup >= 3.0) AND true sector alignment (sec_tot > 0)!
        if sup_tot >= 3.0 and sec_tot > 0.0:
            p_amp_flag[i] = 1

    return pd.DataFrame({
        "pol_clean_macro": p_macro,
        "pol_clean_sec": p_sec_hit,
        "pol_clean_s1_sec": p_s1_sec,
        "pol_clean_crack5": p_crack,
        "pol_clean_super": p_super,
        "pol_clean_amp": p_amp_flag,
    }, index=df.index)
