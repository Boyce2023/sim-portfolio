#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_kpl_pit_lib.py — Strictly causal rolling PIT KPL plate membership & 10cm/20cm cross-linkage."""
from __future__ import annotations

import datetime
import json
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _pit_data_lib import KPL_MERGED, MAINLINE_PQ, DATA_DIR, is_valid_theme

SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"

# Subset of official Table 2 KPL_TO_SUB mapping for linking KPL plates to SUB_THEME
KPL_TO_SUB_PRIM: dict[str, str] = {
    "光通信": "SUB_OPTICAL_CPO", "CPO": "SUB_OPTICAL_CPO", "CPO/MPO": "SUB_OPTICAL_CPO",
    "光模块": "SUB_OPTICAL_CPO", "共封装光学": "SUB_OPTICAL_CPO", "光纤概念": "SUB_FIBER_LASER_COMM",
    "PCB概念": "SUB_PCB_CCL", "PCB": "SUB_PCB_CCL", "PCB概念(PCB)": "SUB_PCB_CCL", "覆铜板": "SUB_PCB_CCL",
    "华为概念": "SUB_HUAWEI_ECO", "华为昇腾": "SUB_HUAWEI_ECO", "鸿蒙概念": "SUB_HUAWEI_ECO",
    "华为海思": "SUB_HUAWEI_ECO", "华为汽车": "SUB_HUAWEI_ECO",
    "芯片": "SUB_AI_CHIP_COMPUTE", "半导体": "SUB_SEMI_EQUIP_MAT", "半导体概念": "SUB_SEMI_EQUIP_MAT",
    "半导体设备": "SUB_SEMI_EQUIP_MAT", "光刻机": "SUB_SEMI_EQUIP_MAT", "光刻胶": "SUB_SEMI_EQUIP_MAT",
    "先进封装": "SUB_SEMI_EQUIP_MAT", "存储": "SUB_MEMORY_CHIP", "存储芯片": "SUB_MEMORY_CHIP",
    "算力": "SUB_AI_CHIP_COMPUTE", "算力租赁": "SUB_AI_CHIP_COMPUTE", "液冷": "SUB_LIQUID_COOLING_DC_POWER",
    "数据中心": "SUB_LIQUID_COOLING_DC_POWER", "东数西算": "SUB_AI_CHIP_COMPUTE",
    "人工智能": "SUB_AI_AGENT_SAAS", "AI应用": "SUB_AI_AGENT_SAAS", "AIGC": "SUB_AI_AGENT_SAAS",
    "大模型": "SUB_AI_AGENT_SAAS", "AI智能体": "SUB_AI_AGENT_SAAS", "DeepSeek": "SUB_AI_AGENT_SAAS",
    "机器人概念": "SUB_HUMANOID_ROBOT", "人形机器人": "SUB_HUMANOID_ROBOT", "减速器": "SUB_HUMANOID_ROBOT",
    "商业航天": "SUB_COMMERCIAL_SPACE", "卫星导航": "SUB_COMMERCIAL_SPACE", "卫星互联网": "SUB_COMMERCIAL_SPACE",
    "低空经济": "SUB_LOW_ALTITUDE_EVTOL", "无人机": "SUB_LOW_ALTITUDE_EVTOL", "飞行汽车": "SUB_LOW_ALTITUDE_EVTOL",
    "军工": "SUB_DEFENSE_AERO", "军工概念": "SUB_DEFENSE_AERO",
    "医药": "SUB_INNOVATIVE_PHARMA", "创新药": "SUB_INNOVATIVE_PHARMA", "减肥药": "SUB_INNOVATIVE_PHARMA",
    "中药": "SUB_TCM_PHARMA_RETAIL", "医疗器械": "SUB_MEDTECH_SERVICE", "病毒防治": "SUB_INNOVATIVE_PHARMA",
    "锂电池": "SUB_LITHIUM_BATTERY", "锂矿": "SUB_LITHIUM_BATTERY",
    "固态电池": "SUB_SOLID_STATE_BATTERY", "钠电池": "SUB_SOLID_STATE_BATTERY",
    "储能": "SUB_ENERGY_STORAGE_GRID", "智能电网": "SUB_ENERGY_STORAGE_GRID", "特高压": "SUB_ENERGY_STORAGE_GRID",
    "电网设备": "SUB_ENERGY_STORAGE_GRID", "光伏": "SUB_SOLAR_PV", "风电": "SUB_WIND_POWER",
    "核电": "SUB_NUCLEAR_FUSION", "可控核聚变": "SUB_NUCLEAR_FUSION", "氢能源": "SUB_HYDROGEN_GREEN_FUEL",
    "稀土永磁": "SUB_RAREEARTH_MINOR_METAL", "稀土": "SUB_RAREEARTH_MINOR_METAL", "有色金属": "SUB_COPPER_ALUMINUM",
    "黄金": "SUB_GOLD_PRECIOUS", "黄金概念": "SUB_GOLD_PRECIOUS", "化工": "SUB_CHEMICAL_CYCLICAL",
    "新材料概念": "SUB_SPECIALTY_MATERIALS", "新能源汽车": "SUB_EV_OEM", "汽车零部件": "SUB_AUTO_PARTS",
    "智能驾驶": "SUB_AUTO_DRIVING", "无人驾驶": "SUB_AUTO_DRIVING", "消费电子": "SUB_CONSUMER_ELEC_APPLE",
    "端侧AI": "SUB_CONSUMER_ELEC_APPLE", "AI眼镜": "SUB_CONSUMER_ELEC_APPLE",
    "数字经济": "SUB_DATA_ELEMENT_DIGITAL", "数据要素": "SUB_DATA_ELEMENT_DIGITAL",
    "信创": "SUB_CYBERSEC_XINCHUANG", "国产软件": "SUB_CYBERSEC_XINCHUANG",
    "工业母机": "SUB_CNC_AUTOMATION", "文化传媒": "SUB_GAMING_MEDIA", "游戏": "SUB_GAMING_MEDIA",
    "食品饮料": "SUB_FOOD_BEV_NEWCONSUME", "白酒": "SUB_BAIJIU", "农业": "SUB_AGRI_HOG_SEED",
    "证券": "SUB_BROKER_FINTECH", "互联网金融": "SUB_BROKER_FINTECH", "数字货币": "SUB_BROKER_FINTECH",
    "银行": "SUB_BANK_HIGH_DIVIDEND", "房地产": "SUB_REAL_ESTATE", "地产链": "SUB_REAL_ESTATE",
    "基础建设": "SUB_INFRA_CEMENT", "物流": "SUB_EXPRESS_LOGISTICS", "跨境电商": "SUB_SHIPPING_EXPORT",
    "旅游": "SUB_TRAVEL_AVIATION", "环保": "SUB_ENV_CARBON", "碳中和": "SUB_ENV_CARBON",
    "石油石化": "SUB_OIL_GAS", "煤炭": "SUB_COAL_THERMAL", "电力": "SUB_COAL_THERMAL",
    "并购重组": "SUB_SOE_MA", "国企改革": "SUB_SOE_MA", "中字头": "SUB_SOE_MA",
    "通信": "SUB_HIGHSPEED_CONNECT_COPPER", "高速铜缆": "SUB_HIGHSPEED_CONNECT_COPPER", "铜连接": "SUB_HIGHSPEED_CONNECT_COPPER",
    "脑机接口": "SUB_QUANTUM_BCI", "量子科技": "SUB_QUANTUM_BCI", "CXO": "SUB_CXO_LIFE_SCI",
}


def build_kpl_20cm_features(df_all: pd.DataFrame, max_dt: str) -> pd.DataFrame:
    """Strictly causal rolling PIT KPL plate linkage (<= T-1) for all 20cm stocks on T >= 2021-01-04."""
    kpl_by_dt: dict[str, list[tuple[str, list[str]]]] = {}
    with open(KPL_MERGED, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            dt_s = str(d.get("date", ""))[:10]
            if not dt_s or dt_s > max_dt:
                continue
            pls = []
            for p in d.get("plates", []):
                pn = str(p.get("plate", "") or "").strip()
                if not is_valid_theme(pn):
                    continue
                stks = [str(s[0]).strip()[:6].zfill(6) for s in p.get("stocks", []) if s]
                if stks:
                    pls.append((pn, stks))
            if pls:
                kpl_by_dt[dt_s] = pls

    # Fast vector extraction without full 5M-row sort
    sub_s = df_all[df_all["dt"] >= "2020-12-01"]
    cal_dates = sorted(sub_s["dt"].unique().tolist())

    day_10_zt: dict[str, dict[str, tuple[int, float, float]]] = defaultdict(dict)
    day_all_open: dict[str, dict[str, tuple[float, bool]]] = defaultdict(dict)
    day_20_stats: dict[str, dict[str, tuple[float, float, float, float, bool]]] = defaultdict(dict)
    mkt_10_max_streak: dict[str, int] = defaultdict(int)

    dts_a = sub_s["dt"].to_numpy()
    c6_a = sub_s["c6"].to_numpy()
    i20_a = sub_s["is_20cm"].to_numpy(bool)
    ist_a = sub_s["is_st"].to_numpy(bool)
    izt_a = sub_s["is_zt"].to_numpy(bool)
    str_a = sub_s["streak"].to_numpy(np.int32)
    opr_a = sub_s["open_ret"].fillna(0.0).to_numpy(np.float64)
    yzo_a = sub_s["is_yizi_open"].to_numpy(bool)
    r5_a = sub_s["ret_5d"].fillna(0.0).to_numpy(np.float64)
    r5_m_a = sub_s["ret_5d"].fillna(-9.0).to_numpy(np.float64)
    r10_a = sub_s["ret_10d"].fillna(0.0).to_numpy(np.float64)
    a20_a = sub_s["amt_20d_mean"].fillna(0.0).to_numpy(np.float64)
    a60_a = sub_s["amt_60d_mean"].fillna(0.0).to_numpy(np.float64)
    t20_a = sub_s["turn_20d_mean"].fillna(0.0).to_numpy(np.float64)

    for dt_v, c6_v, is20_v, isst_v, izt_v, st_v, op_v, yz_v, r5_v, r5m_v, r10_v, a20_v, a60_v, t20_v in zip(
        dts_a, c6_a, i20_a, ist_a, izt_a, str_a, opr_a, yzo_a, r5_a, r5_m_a, r10_a, a20_a, a60_a, t20_a
    ):
        day_all_open[dt_v][c6_v] = (float(op_v), bool(yz_v))
        if (not isst_v) and is20_v:
            day_20_stats[dt_v][c6_v] = (float(a20_v), float(a60_v), float(t20_v), float(r5m_v), bool(izt_v))
        elif (not isst_v) and (not is20_v) and izt_v:
            st_i = int(st_v)
            day_10_zt[dt_v][c6_v] = (st_i, float(r5_v), float(r10_v))
            if st_i > mkt_10_max_streak[dt_v]:
                mkt_10_max_streak[dt_v] = st_i

    # Warm up KPL rolling memberships strictly before 2020-12-01
    plate_last_180: dict[str, dict[str, int]] = defaultdict(dict)
    plate_last_365: dict[str, dict[str, int]] = defaultdict(dict)
    for dt_k in sorted(kpl_by_dt.keys()):
        if dt_k >= "2020-12-01":
            break
        o_k = datetime.date.fromisoformat(dt_k).toordinal()
        for pn, stks in kpl_by_dt[dt_k]:
            d180, d365 = plate_last_180[pn], plate_last_365[pn]
            for c6 in stks:
                d180[c6] = o_k
                d365[c6] = o_k

    rows: list[dict[str, Any]] = []
    for idx_d in range(1, len(cal_dates)):
        sig_dt = cal_dates[idx_d - 1]
        buy_dt = cal_dates[idx_d]
        o_sig = datetime.date.fromisoformat(sig_dt).toordinal()

        # Update rolling KPL memberships up to sig_dt (T-1)
        pls_t1 = kpl_by_dt.get(sig_dt, [])
        for pn, stks in pls_t1:
            d180, d365 = plate_last_180[pn], plate_last_365[pn]
            for c6 in stks:
                d180[c6] = o_sig
                d365[c6] = o_sig

        if buy_dt < "2021-01-04" or not pls_t1:
            continue

        zt10_t1 = day_10_zt.get(sig_dt, {})
        st20_t1 = day_20_stats.get(sig_dt, {})
        op_t = day_all_open.get(buy_dt, {})
        mkt_top_b = mkt_10_max_streak.get(sig_dt, 0)

        # Rank active plates on sig_dt by size
        pls_sorted = sorted(pls_t1, key=lambda x: len(x[1]), reverse=True)
        stk_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for rk_idx, (pn, stks_day) in enumerate(pls_sorted, start=1):
            p_sz = len(stks_day)
            # Prune expired >180d and >365d lazily
            d180 = {c: od for c, od in plate_last_180[pn].items() if (o_sig - od) <= 180}
            d365 = {c: od for c, od in plate_last_365[pn].items() if (o_sig - od) <= 365}
            plate_last_180[pn] = d180
            plate_last_365[pn] = d365
            mem180 = set(d180.keys())
            mem365 = set(d365.keys())

            # 10cm ZT dragons in this plate (either on sig_dt KPL list or 180d members)
            p_zt10 = [(c, *zt10_t1[c]) for c in mem180 if c in zt10_t1]
            max_b10 = max((x[1] for x in p_zt10), default=0)
            cnt_2b = sum(1 for x in p_zt10 if x[1] >= 2)
            cnt_3b = sum(1 for x in p_zt10 if x[1] >= 3)
            cnt_4b = sum(1 for x in p_zt10 if x[1] >= 4)
            if max_b10 > 0:
                tops = [x for x in p_zt10 if x[1] == max_b10]
                d10_op = max(op_t.get(x[0], (0.0, False))[0] for x in tops)
                d10_yz = any(op_t.get(x[0], (0.0, False))[1] for x in tops)
                d10_r5 = max(x[2] for x in tops)
                d10_r10 = max(x[3] for x in tops)
            else:
                d10_op, d10_yz, d10_r5, d10_r10 = 0.0, False, 0.0, 0.0

            # 20cm members in plate on sig_dt
            m20_365 = [(c, *st20_t1[c]) for c in mem365 if c in st20_t1]
            if not m20_365:
                continue
            m20_180 = [x for x in m20_365 if x[0] in mem180]
            amt20_rk_map = {x[0]: i + 1 for i, x in enumerate(sorted(m20_180, key=lambda z: z[1], reverse=True))}
            amt60_rk_map = {x[0]: i + 1 for i, x in enumerate(sorted(m20_180, key=lambda z: z[2], reverse=True))}
            turn20_rk_map = {x[0]: i + 1 for i, x in enumerate(sorted(m20_180, key=lambda z: z[3], reverse=True))}
            ret5_rk_map = {x[0]: i + 1 for i, x in enumerate(sorted(m20_180, key=lambda z: z[4], reverse=True))}
            p20_zt_cnt = sum(1 for x in m20_180 if x[5])

            for c6, *_ in m20_365:
                in180 = c6 in mem180
                stk_hits[c6].append({
                    "plate": pn, "in180": in180, "p_sz": p_sz, "p_rk": rk_idx,
                    "max_b10": max_b10, "cnt_2b": cnt_2b, "cnt_3b": cnt_3b, "cnt_4b": cnt_4b,
                    "is_mkt_top": int(max_b10 > 0 and max_b10 == mkt_top_b),
                    "d10_op": d10_op, "d10_yz": int(d10_yz), "d10_r5": d10_r5, "d10_r10": d10_r10,
                    "p20_zt": p20_zt_cnt,
                    "amt20_rk": amt20_rk_map.get(c6, 999),
                    "amt60_rk": amt60_rk_map.get(c6, 999),
                    "turn20_rk": turn20_rk_map.get(c6, 999),
                    "ret5_rk": ret5_rk_map.get(c6, 999),
                })

        for c6, hits in stk_hits.items():
            h180 = [h for h in hits if h["in180"]]
            # Best dragon-led plate (for PB1 & PB2) and best climax plate (for PB3)
            pool_use = h180 if h180 else hits
            b_d10 = max(pool_use, key=lambda h: (h["max_b10"], h["p_sz"], -h["p_rk"]))
            b_cli = max(pool_use, key=lambda h: (h["p_sz"], h["max_b10"], -h["p_rk"]))
            rows.append({
                "dt": buy_dt, "c6": c6, "kpl180_hit": int(bool(h180)), "kpl365_hit": 1,
                "d10_plate": b_d10["plate"], "d10_sub": KPL_TO_SUB_PRIM.get(b_d10["plate"], ""),
                "d10_max_streak": b_d10["max_b10"], "d10_cnt_2b": b_d10["cnt_2b"],
                "d10_cnt_3b": b_d10["cnt_3b"], "d10_cnt_4b": b_d10["cnt_4b"],
                "d10_is_mkt_top": b_d10["is_mkt_top"], "d10_open_ret": b_d10["d10_op"],
                "d10_yizi_open": b_d10["d10_yz"], "d10_ret_5d": b_d10["d10_r5"], "d10_ret_10d": b_d10["d10_r10"],
                "d10_p_sz": b_d10["p_sz"], "d10_p_rk": b_d10["p_rk"], "d10_ret5_rk": b_d10["ret5_rk"],
                "d10_amt20_rk": b_d10["amt20_rk"], "d10_in180": int(b_d10["in180"]),
                "cli_plate": b_cli["plate"], "cli_sub": KPL_TO_SUB_PRIM.get(b_cli["plate"], ""),
                "cli_p_sz": b_cli["p_sz"], "cli_p_rk": b_cli["p_rk"], "cli_p20_zt": b_cli["p20_zt"],
                "cli_max_b10": b_cli["max_b10"],
                "cli_amt20_rk": b_cli["amt20_rk"], "cli_amt60_rk": b_cli["amt60_rk"],
                "cli_turn20_rk": b_cli["turn20_rk"], "cli_in180": int(b_cli["in180"]),
            })
    return pd.DataFrame(rows)


def attach_sw2_and_mainline_pit(df: pd.DataFrame, max_dt: str) -> pd.DataFrame:
    """Attach strictly PIT SW2 + Table 2 mainline reflexivity (ZERO fwd_* columns!)."""
    sw = pd.read_parquet(SW_PIT_PQ)
    sw["c6"] = sw["code"].astype(str).str[-6:].str.zfill(6)
    sw = sw[sw["sw2"].notna()].copy()
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10].replace({"": "2099-12-31", "None": "2099-12-31", "nan": "2099-12-31"})
    sched: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in sw[["c6", "sd", "ed", "sw2"]].itertuples(index=False):
        if r.sd <= max_dt:
            sched[r.c6].append((r.sd, r.ed, str(r.sw2)))
    for k in sched:
        sched[k].sort()

    res_sw = []
    for c6, sdt in zip(df["c6"], df["sig_dt"].fillna("")):
        chosen = ""
        for sd_i, ed_i, nm_i in sched.get(c6, ()):
            if sd_i <= sdt <= ed_i:
                chosen = nm_i
        if not chosen and sched.get(c6):
            chosen = sched[c6][-1][2] if sched[c6][-1][0] <= sdt else ""
        res_sw.append(chosen)
    df = df.copy()
    df["sw2_id"] = res_sw

    use_cols = [
        "trade_date", "theme_layer", "theme_id", "quadrant", "F_spiral_break_alert",
        "F_diffusion_relay_5d", "F_20cm_elastic_cnt_2d", "F_beacon_20cm_08_cnt_2d",
        "F_early_seal_ratio_2d", "score_track2_money", "F_big_core_net",
        "F_amt_share_2d_chg", "F_rel_spread_ratio_2d", "ex_10d_prior",
        "amt_surge_20d", "F_consec_zt_2d",
    ]
    assert not any(c.startswith("fwd_") for c in use_cols)
    mr = pd.read_parquet(MAINLINE_PQ, columns=use_cols, filters=[("trade_date", "<=", max_dt)])

    mr_sw2 = mr[mr["theme_layer"] == "SW2"].drop(columns=["theme_layer"]).drop_duplicates(["trade_date", "theme_id"])
    ren_sw2 = {c: f"sw2_{c}" for c in use_cols[3:]}
    mr_sw2 = mr_sw2.rename(columns={"trade_date": "sig_dt", "theme_id": "sw2_id", **ren_sw2})
    df = df.merge(mr_sw2, on=["sig_dt", "sw2_id"], how="left")

    mr_sub = mr[mr["theme_layer"] == "SUB_THEME"].drop(columns=["theme_layer"]).drop_duplicates(["trade_date", "theme_id"])
    ren_sub = {c: f"sub_{c}" for c in use_cols[3:]}
    mr_sub_cli = mr_sub.rename(columns={"trade_date": "sig_dt", "theme_id": "cli_sub", **ren_sub})
    df = df.merge(mr_sub_cli, on=["sig_dt", "cli_sub"], how="left")
    ren_d10 = {c: f"d10sub_{c}" for c in use_cols[3:]}
    mr_sub_d10 = mr_sub.rename(columns={"trade_date": "sig_dt", "theme_id": "d10_sub", **ren_d10})
    df = df.merge(mr_sub_d10, on=["sig_dt", "d10_sub"], how="left")
    return df
