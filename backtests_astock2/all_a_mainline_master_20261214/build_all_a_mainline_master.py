#!/opt/homebrew/bin/python3.13
"""Build 5-year strict PIT all-A mainline master & live cognitive master.

Outputs (atomic tmp -> os.replace, parquet zstd):
  1. sim-portfolio/data/mainline_master/all_a_mainline_pit_5y.parquet
  2. sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet
  3. sim-portfolio/data/mainline_master/all_a_mainline_live_master.json

Hard rules:
  - Zero yfinance, zero valuation/financial-ratio fields (PE/PS/PB/ROE/GM).
  - Exclude .BJ (code6 starting with 4, 8, or 92).
  - Strict PIT zero-drift under --truncate-date YYYY-MM-DD:
      * deep_l2_*_2026.json NEVER enters pit_5y.
      * buwen_mainline_overrides.json applies strictly when effective_date <= as_of_date.
      * Every slice is computed strictly from timestamps <= as_of_date.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
WORK_DIR_DEFAULT = REPO_ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214"
OUT_DIR_DEFAULT = REPO_ROOT / "sim-portfolio/data/mainline_master"
DATA_DIR = REPO_ROOT / "sim-portfolio/data"

DAILY_ACTIVE_PATH = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DAILY_DELISTED_PATH = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
SFC_PATH = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
FUNDAMENTALS_PATH = DATA_DIR / "a_fundamentals_pit_2015_2026.parquet"
CONCEPT_BIZ_PATH = DATA_DIR / "a_concept_business_pit.parquet"
SW_PIT_PATH = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
KPL_JSONL_PATH = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
SUBSECTOR_KB_PATH = DATA_DIR / "stock_subsector_kb.json"

FORBIDDEN_VAL_KEYS = {
    "pe", "ps", "pb", "roe", "gross_margin", "xsmll", "weightavg_roe",
    "target_price", "rating", "pe_ttm", "pb_mrq", "fwd_pe", "fwd_ps",
}

TIER_ORDER = {
    "T1_双硬核核心": 1,
    "T2_中军与新切活票": 2,
    "T3_弱共振慢票": 3,
    "T4_边缘观察": 4,
}


def is_bj_code(code6: str) -> bool:
    c = str(code6 or "").strip()
    return (len(c) != 6) or (not c.isdigit()) or c.startswith(("4", "8", "92"))


def normalize_code6(raw: Any) -> str:
    s = str(raw or "").strip()
    if s.upper().endswith(".BJ"):
        return ""
    m = re.search(r"(\d{6})", s)
    if not m:
        return ""
    c = m.group(1)
    return "" if is_bj_code(c) else c


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.parquet")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


SW2_FALLBACK_MAP: dict[str, tuple[str, str]] = {
    "贵金属": ("ML_GOLD_PRECIOUS", "L2_GLD_MINING"),
    "工业金属": ("ML_COPPER_ALUMINUM", "L2_CA_COPPER_BASE"),
    "小金属": ("ML_RAREEARTH_MINOR_METAL", "L2_RE_MINOR_STRAT"),
    "金属新材料": ("ML_RAREEARTH_MINOR_METAL", "L2_RE_RAREEARTH_MAG"),
    "能源金属": ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_LITHIUM_SODIUM"),
    "光伏设备": ("ML_SOLAR_WIND", "L2_SW_SOLAR_PV"),
    "风电设备": ("ML_SOLAR_WIND", "L2_SW_WIND_POWER"),
    "电池": ("ML_SOLID_LITHIUM_BATTERY", "L2_BAT_CELL_MATERIALS"),
    "电网设备": ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT"),
    "其他电源设备Ⅱ": ("ML_STORAGE_GRID_EXPORT", "L2_SG_STORAGE"),
    "电机Ⅱ": ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO"),
    "半导体": ("ML_MEMORY_DOMESTIC_IC", "L2_IC_POWER_ANALOG"),
    "电子化学品Ⅱ": ("ML_SEMI_EQUIP_MAT_PACK", "L2_SEMI_MATERIALS"),
    "消费电子": ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_APPLE_FOLD"),
    "光学光电子": ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE"),
    "元件": ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE"),
    "通信设备": ("ML_OVERSEAS_AI_COMPUTE", "L2_OAI_OPTICAL_INTERCONNECT"),
    "通信服务": ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING"),
    "军工电子Ⅱ": ("ML_DEFENSE_MILITARY", "L2_DEF_ELECTRONICS"),
    "航空装备Ⅱ": ("ML_DEFENSE_MILITARY", "L2_DEF_AERO_MISSILE"),
    "航天装备Ⅱ": ("ML_COMMERCIAL_SPACE", "L2_SPC_ROCKET_SAT"),
    "航海装备Ⅱ": ("ML_DEFENSE_MILITARY", "L2_DEF_NAVAL_GROUND"),
    "地面兵装Ⅱ": ("ML_DEFENSE_MILITARY", "L2_DEF_NAVAL_GROUND"),
    "中药Ⅱ": ("ML_MEDTECH_AI_BCI", "L2_MED_TCM_PHARMACY"),
    "医药商业": ("ML_MEDTECH_AI_BCI", "L2_MED_TCM_PHARMACY"),
    "医疗器械": ("ML_MEDTECH_AI_BCI", "L2_MED_EQUIP_IVD"),
    "医疗服务": ("ML_INNOVATIVE_PHARMA_CXO", "L2_PHM_CXO_BIO"),
    "化学制药": ("ML_INNOVATIVE_PHARMA_CXO", "L2_PHM_INNOVATIVE_GLP1"),
    "生物制品": ("ML_INNOVATIVE_PHARMA_CXO", "L2_PHM_CXO_BIO"),
    "农化制品": ("ML_CHEMICAL_MATERIALS", "L2_CHM_FLUORINE_AGRI"),
    "非金属材料Ⅱ": ("ML_CHEMICAL_MATERIALS", "L2_CHM_SPEC_NEWMAT"),
    "乘用车": ("ML_AUTO_EV_AD", "L2_AUTO_OEM"),
    "商用车": ("ML_AUTO_EV_AD", "L2_AUTO_OEM"),
    "汽车零部件": ("ML_AUTO_EV_AD", "L2_AUTO_PARTS"),
    "工程机械": ("ML_CNC_MACHINERY", "L2_CNC_CONSTRUCTION"),
    "轨交设备Ⅱ": ("ML_CNC_MACHINERY", "L2_CNC_RAIL_MINING"),
    "航运港口": ("ML_SHIPPING_LOGISTICS_EXPORT", "L2_SHP_SHIP_SEA"),
    "物流": ("ML_SHIPPING_LOGISTICS_EXPORT", "L2_SHP_ECOM_LOGIS"),
    "航空机场": ("ML_TRAVEL_DUTYFREE_RETAIL", "L2_TRV_TOUR_AVIA_DF"),
    "铁路公路": ("ML_BANK_HIGH_DIVIDEND", "L2_BK_UTILITY_DIV"),
    "旅游及景区": ("ML_TRAVEL_DUTYFREE_RETAIL", "L2_TRV_TOUR_AVIA_DF"),
    "酒店餐饮": ("ML_TRAVEL_DUTYFREE_RETAIL", "L2_TRV_TOUR_AVIA_DF"),
    "旅游零售Ⅱ": ("ML_TRAVEL_DUTYFREE_RETAIL", "L2_TRV_TOUR_AVIA_DF"),
    "饰品": ("ML_GOLD_PRECIOUS", "L2_GLD_JEWELRY"),
    "煤炭开采": ("ML_COAL_OIL_GAS", "L2_COG_COAL"),
    "油气开采Ⅱ": ("ML_COAL_OIL_GAS", "L2_COG_OIL_GAS"),
    "油服工程": ("ML_COAL_OIL_GAS", "L2_COG_OIL_GAS"),
    "白酒Ⅱ": ("ML_CONSUMER_NEW_RETAIL", "L2_CON_BAIJIU_FOOD"),
    "休闲食品": ("ML_CONSUMER_NEW_RETAIL", "L2_CON_NEW_EMOTION"),
}

SW1_FALLBACK_MAP: dict[str, tuple[str, str]] = {
    "交通运输": ("ML_SHIPPING_LOGISTICS_EXPORT", "L2_SHP_ECOM_LOGIS"),
    "传媒": ("ML_DEEPSEEK_AI_APP", "L2_DS_MEDIA_GAME_EDU"),
    "公用事业": ("ML_BANK_HIGH_DIVIDEND", "L2_BK_UTILITY_DIV"),
    "农林牧渔": ("ML_CONSUMER_NEW_RETAIL", "L2_CON_AGRI_HOG"),
    "医药生物": ("ML_INNOVATIVE_PHARMA_CXO", "L2_PHM_INNOVATIVE_GLP1"),
    "商贸零售": ("ML_TRAVEL_DUTYFREE_RETAIL", "L2_TRV_RETAIL_SILVER"),
    "国防军工": ("ML_DEFENSE_MILITARY", "L2_DEF_AERO_MISSILE"),
    "基础化工": ("ML_CHEMICAL_MATERIALS", "L2_CHM_BASIC_FIBER"),
    "家用电器": ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_HOME_APPL"),
    "建筑材料": ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_INFRA_MAT"),
    "建筑装饰": ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_INFRA_MAT"),
    "房地产": ("ML_REAL_ESTATE_INFRA_DEBT", "L2_RE_PROP_DEBT"),
    "有色金属": ("ML_COPPER_ALUMINUM", "L2_CA_COPPER_BASE"),
    "机械设备": ("ML_CNC_MACHINERY", "L2_CNC_MACHINE_AUTO"),
    "汽车": ("ML_AUTO_EV_AD", "L2_AUTO_PARTS"),
    "煤炭": ("ML_COAL_OIL_GAS", "L2_COG_COAL"),
    "环保": ("ML_SOE_MA_ENV_HYDROGEN", "L2_SME_ENV_HYDROGEN"),
    "电力设备": ("ML_STORAGE_GRID_EXPORT", "L2_SG_GRID_EXPORT"),
    "电子": ("ML_CONSUMER_ELEC_AI_EDGE", "L2_CE_PANEL_PASSIVE"),
    "石油石化": ("ML_COAL_OIL_GAS", "L2_COG_OIL_GAS"),
    "社会服务": ("ML_TRAVEL_DUTYFREE_RETAIL", "L2_TRV_TOUR_AVIA_DF"),
    "纺织服饰": ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_FURN_TEXTILE"),
    "综合": ("ML_SOE_MA_ENV_HYDROGEN", "L2_SME_SOE_MA"),
    "美容护理": ("ML_CONSUMER_NEW_RETAIL", "L2_CON_NEW_EMOTION"),
    "计算机": ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_HARMONY_XINCHUANG_DATA"),
    "轻工制造": ("ML_APPLIANCE_HOME_TEXTILE", "L2_APP_FURN_TEXTILE"),
    "通信": ("ML_DOMESTIC_AI_HUAWEI", "L2_DA_IDC_LEASING"),
    "钢铁": ("ML_COPPER_ALUMINUM", "L2_CA_COPPER_BASE"),
    "银行": ("ML_BANK_HIGH_DIVIDEND", "L2_BK_BANKS"),
    "非银金融": ("ML_BROKER_INSURANCE_FINTECH", "L2_FIN_BROKER_INS"),
    "食品饮料": ("ML_CONSUMER_NEW_RETAIL", "L2_CON_BAIJIU_FOOD"),
}


SW1_COMPAT_L1S: dict[str, set[str]] = {
    "交通运输": {"ML_SHIPPING_LOGISTICS_EXPORT", "ML_TRAVEL_DUTYFREE_RETAIL", "ML_BANK_HIGH_DIVIDEND"},
    "传媒": {"ML_DEEPSEEK_AI_APP", "ML_CONSUMER_NEW_RETAIL"},
    "公用事业": {"ML_BANK_HIGH_DIVIDEND", "ML_NUCLEAR_FUSION", "ML_STORAGE_GRID_EXPORT", "ML_SOE_MA_ENV_HYDROGEN"},
    "农林牧渔": {"ML_CONSUMER_NEW_RETAIL"},
    "医药生物": {"ML_INNOVATIVE_PHARMA_CXO", "ML_MEDTECH_AI_BCI"},
    "商贸零售": {"ML_TRAVEL_DUTYFREE_RETAIL", "ML_CONSUMER_NEW_RETAIL", "ML_SHIPPING_LOGISTICS_EXPORT"},
    "国防军工": {"ML_DEFENSE_MILITARY", "ML_COMMERCIAL_SPACE", "ML_LOW_ALTITUDE_EVTOL"},
    "基础化工": {"ML_CHEMICAL_MATERIALS", "ML_SOLID_LITHIUM_BATTERY"},
    "家用电器": {"ML_APPLIANCE_HOME_TEXTILE"},
    "建筑材料": {"ML_REAL_ESTATE_INFRA_DEBT"},
    "建筑装饰": {"ML_REAL_ESTATE_INFRA_DEBT"},
    "房地产": {"ML_REAL_ESTATE_INFRA_DEBT"},
    "有色金属": {"ML_GOLD_PRECIOUS", "ML_COPPER_ALUMINUM", "ML_RAREEARTH_MINOR_METAL", "ML_SOLID_LITHIUM_BATTERY"},
    "机械设备": {"ML_CNC_MACHINERY", "ML_HUMANOID_ROBOT", "ML_SOLAR_WIND", "ML_NUCLEAR_FUSION", "ML_SOLID_LITHIUM_BATTERY"},
    "汽车": {"ML_AUTO_EV_AD"},
    "煤炭": {"ML_COAL_OIL_GAS"},
    "环保": {"ML_SOE_MA_ENV_HYDROGEN"},
    "电力设备": {"ML_SOLID_LITHIUM_BATTERY", "ML_STORAGE_GRID_EXPORT", "ML_SOLAR_WIND", "ML_NUCLEAR_FUSION"},
    "电子": {"ML_SEMI_EQUIP_MAT_PACK", "ML_MEMORY_DOMESTIC_IC", "ML_CONSUMER_ELEC_AI_EDGE", "ML_OVERSEAS_AI_COMPUTE"},
    "石油石化": {"ML_COAL_OIL_GAS", "ML_CHEMICAL_MATERIALS"},
    "社会服务": {"ML_TRAVEL_DUTYFREE_RETAIL", "ML_CONSUMER_NEW_RETAIL"},
    "纺织服饰": {"ML_APPLIANCE_HOME_TEXTILE", "ML_GOLD_PRECIOUS"},
    "综合": {"ML_SOE_MA_ENV_HYDROGEN"},
    "美容护理": {"ML_CONSUMER_NEW_RETAIL", "ML_MEDTECH_AI_BCI"},
    "计算机": {"ML_DOMESTIC_AI_HUAWEI", "ML_DEEPSEEK_AI_APP", "ML_QUANTUM_CYBERSEC", "ML_BROKER_INSURANCE_FINTECH"},
    "轻工制造": {"ML_APPLIANCE_HOME_TEXTILE"},
    "通信": {"ML_OVERSEAS_AI_COMPUTE", "ML_DOMESTIC_AI_HUAWEI", "ML_COMMERCIAL_SPACE", "ML_QUANTUM_CYBERSEC"},
    "钢铁": {"ML_COPPER_ALUMINUM", "ML_REAL_ESTATE_INFRA_DEBT"},
    "银行": {"ML_BANK_HIGH_DIVIDEND"},
    "非银金融": {"ML_BROKER_INSURANCE_FINTECH"},
    "食品饮料": {"ML_CONSUMER_NEW_RETAIL"},
}


def load_taxonomy(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    l1_names: dict[str, str] = {}
    l2_names: dict[str, str] = {}
    l2_to_l1: dict[str, str] = {}
    l1_default_l2: dict[str, str] = {}
    for m in raw.get("mainlines", []):
        l1_id = str(m["l1_id"])
        l1_names[l1_id] = str(m["l1_name"])
        subs = m.get("subsectors", [])
        if subs:
            l1_default_l2[l1_id] = str(subs[0]["l2_id"])
        for s in subs:
            l2_id = str(s["l2_id"])
            l2_names[l2_id] = str(s["l2_name"])
            l2_to_l1[l2_id] = l1_id
    return {
        "raw": raw,
        "l1_names": l1_names,
        "l2_names": l2_names,
        "l2_to_l1": l2_to_l1,
        "l1_default_l2": l1_default_l2,
    }


def load_overrides(path: Path, truncate_date: str | None = None) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    ovs = raw.get("overrides", {})
    out: dict[str, dict[str, Any]] = {}
    for k, rec in ovs.items():
        c6 = normalize_code6(rec.get("code6") or k)
        if not c6:
            continue
        eff = str(rec.get("effective_date") or "9999-12-31")[:10]
        if truncate_date and eff > truncate_date:
            continue
        item = dict(rec)
        item["code6"] = c6
        item["effective_date"] = eff
        out[c6] = item
    return out


def load_pit_universe_and_names(truncate_date: str | None = None) -> dict[str, Any]:
    """Load strictly PIT monthly as_of_dates, active+delisted universe, PIT names, and 60d explosive flags."""
    act = pd.read_parquet(DAILY_ACTIVE_PATH, columns=["date", "ticker", "adj_close"])
    delist = pd.read_parquet(DAILY_DELISTED_PATH, columns=["date", "ticker", "adj_close"])
    act["date_s"] = pd.to_datetime(act["date"]).dt.strftime("%Y-%m-%d")
    delist["date_s"] = pd.to_datetime(delist["date"]).dt.strftime("%Y-%m-%d")
    if truncate_date:
        act = act[act["date_s"] <= truncate_date]
        delist = delist[delist["date_s"] <= truncate_date]
    act["code6"] = act["ticker"].astype(str).str.slice(0, 6)
    delist["code6"] = delist["ticker"].astype(str).str.slice(0, 6)
    act = act[~act["ticker"].astype(str).str.endswith(".BJ") & ~act["code6"].str.startswith(("4", "8", "92"))]
    delist = delist[~delist["ticker"].astype(str).str.endswith(".BJ") & ~delist["code6"].str.startswith(("4", "8", "92"))]

    dts = sorted(act["date_s"].unique())
    by_m = {d[:7]: d for d in dts if d >= "2021-01-01"}
    as_of_dates = [by_m[m] for m in sorted(by_m)]
    delisted_codes = set(delist["code6"].unique())

    comb = pd.concat([act[["date_s", "code6", "adj_close"]], delist[["date_s", "code6", "adj_close"]]], ignore_index=True)
    comb = comb[comb["date_s"] >= "2020-06-01"].drop_duplicates(["date_s", "code6"], keep="last")
    comb["ym"] = comb["date_s"].str.slice(0, 7)
    # Per (ym, code6) max trade date -> fast strictly-PIT universe per slice
    ym_max = comb.groupby(["ym", "code6"], as_index=False)["date_s"].max()
    ym_max_by_ym = {ym: g.set_index("code6")["date_s"].to_dict() for ym, g in ym_max.groupby("ym")}

    # Strictly PIT 60-trading-day explosive surge/limit-up detector for dragon_decouple_flag
    explosive_by_date: dict[str, set[str]] = {}
    px = comb[comb["date_s"] >= "2020-09-01"].pivot(index="date_s", columns="code6", values="adj_close").sort_index()
    if not px.empty:
        arr = px.to_numpy(dtype=np.float64)
        arr = np.where(arr > 0.0, arr, np.nan)
        ret = np.full_like(arr, np.nan)
        ret[1:] = arr[1:] / arr[:-1] - 1.0
        px_dates = list(px.index)
        px_codes = np.array(px.columns, dtype=object)
        date_to_pos = {d: i for i, d in enumerate(px_dates)}
        for d in as_of_dates:
            pos = date_to_pos.get(d)
            if pos is None:
                cands = [i for i, x in enumerate(px_dates) if x <= d]
                pos = cands[-1] if cands else None
            if pos is None:
                explosive_by_date[d] = set()
                continue
            lo = max(0, pos - 59)
            w_px = arr[lo:pos + 1]
            w_ret = ret[lo:pos + 1]
            has_px = np.any(np.isfinite(w_px), axis=0)
            surge = np.full(w_px.shape[1], np.nan, dtype=np.float64)
            if np.any(has_px):
                sub_px = w_px[:, has_px]
                mx = np.nanmax(sub_px, axis=0)
                mn = np.nanmin(sub_px, axis=0)
                surge[has_px] = np.divide(mx, mn, out=np.full_like(mx, np.nan), where=mn > 0.0) - 1.0
            zt_cnt = np.nansum(w_ret >= 0.095, axis=0)
            exp_mask = (surge >= 0.80) | (zt_cnt >= 4)
            explosive_by_date[d] = set(px_codes[exp_mask].tolist())

    # Strictly PIT stock names from stock_flow_chip_pit + fundamentals + concept_biz
    sfc = pd.read_parquet(SFC_PATH, columns=["date", "code6", "name"])
    sfc["date_s"] = pd.to_datetime(sfc["date"]).dt.strftime("%Y-%m-%d")
    if truncate_date:
        sfc = sfc[sfc["date_s"] <= truncate_date]
    sfc = sfc[sfc["name"].notna() & (sfc["name"].astype(str).str.strip() != "")]
    sfc["ym"] = sfc["date_s"].str.slice(0, 7)
    sfc_last = sfc.sort_values("date_s").drop_duplicates(["ym", "code6"], keep="last")
    sfc_by_ym = {
        ym: dict(zip(g["code6"], zip(g["date_s"], g["name"].astype(str).str.strip())))
        for ym, g in sfc_last.groupby("ym")
    }

    fun = pd.read_parquet(FUNDAMENTALS_PATH, columns=["SECURITY_CODE", "SECURITY_NAME_ABBR", "NOTICE_DATE"])
    fun["date_s"] = pd.to_datetime(fun["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if truncate_date:
        fun = fun[fun["date_s"] <= truncate_date]
    fun = fun[fun["SECURITY_NAME_ABBR"].notna()].sort_values("date_s")
    fun["ym"] = fun["date_s"].str.slice(0, 7)
    fun_last = fun.drop_duplicates(["ym", "SECURITY_CODE"], keep="last")
    fun_by_ym = {
        ym: dict(zip(g["SECURITY_CODE"].astype(str).str.zfill(6), zip(g["date_s"], g["SECURITY_NAME_ABBR"].astype(str).str.strip())))
        for ym, g in fun_last.groupby("ym")
    }

    # Build chronological PIT active codes and forward-only PIT names per as_of_date
    all_yms_sorted = sorted(set(ym_max_by_ym.keys()) | set(sfc_by_ym.keys()) | set(fun_by_ym.keys()))
    latest_trade: dict[str, str] = {}
    latest_name: dict[str, str] = {}
    ym_ptr = 0
    univ_by_date: dict[str, pd.DataFrame] = {}
    for d in as_of_dates:
        ym = d[:7]
        while ym_ptr < len(all_yms_sorted) and all_yms_sorted[ym_ptr] <= ym:
            cur_ym = all_yms_sorted[ym_ptr]
            for c, td in ym_max_by_ym.get(cur_ym, {}).items():
                if td <= d and td > latest_trade.get(c, ""):
                    latest_trade[c] = td
            for c, (nd, nm) in fun_by_ym.get(cur_ym, {}).items():
                if nm and nd <= d:
                    latest_name[c] = nm
            for c, (nd, nm) in sfc_by_ym.get(cur_ym, {}).items():
                if nm and nd <= d:
                    latest_name[c] = nm
            ym_ptr += 1
        cutoff = (dt.date.fromisoformat(d) - dt.timedelta(days=180)).isoformat()
        active_codes = sorted(c for c, td in latest_trade.items() if td >= cutoff)
        univ_by_date[d] = pd.DataFrame({
            "code6": active_codes,
            "name": [latest_name.get(c, c) for c in active_codes],
            "is_delisted": [c in delisted_codes for c in active_codes],
        })

    active_live_codes = sorted(act["code6"].unique())
    return {
        "as_of_dates": as_of_dates,
        "univ_by_date": univ_by_date,
        "delisted_codes": delisted_codes,
        "active_live_codes": active_live_codes,
        "latest_names": dict(latest_name),
        "explosive_by_date": explosive_by_date,
    }



def load_pit_sw_lookup(as_of_dates: list[str], truncate_date: str | None = None) -> dict[str, dict[str, tuple[str, str, str]]]:
    """Build strictly PIT SW2021 lookup per as_of_date: code6 -> (sw1, sw2, sw3)."""
    sw = pd.read_parquet(SW_PIT_PATH, columns=["code", "sw1", "sw2", "sw3", "start_date", "is_sw2021"])
    sw = sw[(sw["is_sw2021"] == True) & sw["sw1"].notna()].copy()
    sw["code6"] = sw["code"].astype(str).str.slice(0, 6).str.zfill(6)
    sw["start_s"] = sw["start_date"].astype(str).str.slice(0, 10)
    if truncate_date:
        sw = sw[sw["start_s"] <= truncate_date]
    sw = sw.sort_values("start_s")
    records = list(zip(sw["start_s"], sw["code6"], sw["sw1"].fillna(""), sw["sw2"].fillna(""), sw["sw3"].fillna("")))
    ptr = 0
    cur: dict[str, tuple[str, str, str]] = {}
    out: dict[str, dict[str, tuple[str, str, str]]] = {}
    for d in as_of_dates:
        while ptr < len(records) and records[ptr][0] <= d:
            _, c6, s1, s2, s3 = records[ptr]
            cur[c6] = (s1, s2, s3)
            ptr += 1
        out[d] = dict(cur)
    return out


def sw_to_fallback_pair(sw_tuple: tuple[str, str, str] | None) -> tuple[str, str]:
    if not sw_tuple:
        return ("ML_SOE_MA_ENV_HYDROGEN", "L2_SME_SOE_MA")
    s1, s2, _ = sw_tuple
    if s2 in SW2_FALLBACK_MAP:
        return SW2_FALLBACK_MAP[s2]
    if s1 in SW1_FALLBACK_MAP:
        return SW1_FALLBACK_MAP[s1]
    return ("ML_SOE_MA_ENV_HYDROGEN", "L2_SME_SOE_MA")


def _read_and_filter_pit(path: Path, truncate_date: str | None, valid_dates: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required upstream parquet: {path}")
    df = pd.read_parquet(path)
    if "as_of_date" in df.columns:
        df["as_of_date"] = df["as_of_date"].astype(str).str.slice(0, 10)
        if truncate_date:
            df = df[df["as_of_date"] <= truncate_date]
        df = df[df["as_of_date"].isin(valid_dates)]
    if "code6" in df.columns:
        df["code6"] = df["code6"].astype(str).str.slice(0, 6).str.zfill(6)
        df = df[~df["code6"].str.startswith(("4", "8", "92"))]
    return df


def group_by_date(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if df.empty or "as_of_date" not in df.columns:
        return {}
    return {str(d): g.reset_index(drop=True) for d, g in df.groupby("as_of_date", sort=False)}



def _prep_pillar(df: pd.DataFrame | None, cols: list[str], valid_codes: set[str], l2_to_l1: dict[str, str], l1_default_l2: dict[str, str]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["code6", "l1_id", "l2_id"] + cols)
    sub = df[df["code6"].isin(valid_codes)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["code6", "l1_id", "l2_id"] + cols)
    # Normalize l1_id / l2_id against taxonomy
    sub["l2_id"] = sub["l2_id"].fillna("").astype(str)
    sub["l1_id"] = sub["l1_id"].fillna("").astype(str)
    bad_l1 = ~sub["l1_id"].isin(l1_default_l2)
    if bad_l1.any():
        sub.loc[bad_l1, "l1_id"] = sub.loc[bad_l1, "l2_id"].map(l2_to_l1).fillna("")
    sub = sub[sub["l1_id"].isin(l1_default_l2)]
    bad_l2 = ~sub["l2_id"].isin(l2_to_l1)
    if bad_l2.any():
        sub.loc[bad_l2, "l2_id"] = sub.loc[bad_l2, "l1_id"].map(l1_default_l2)
    keep = ["code6", "l1_id", "l2_id"] + [c for c in cols if c in sub.columns]
    sub = sub[keep]
    for c in cols:
        if c not in sub.columns:
            sub[c] = 0.0
    # Aggregate duplicate (code6, l1_id, l2_id) cleanly by max
    num_cols = [c for c in cols if c != "pure_tape_discovery_flag"]
    agg = {c: "max" for c in num_cols}
    if "pure_tape_discovery_flag" in cols:
        agg["pure_tape_discovery_flag"] = "max"
    return sub.groupby(["code6", "l1_id", "l2_id"], as_index=False).agg(agg)


def _merge_debunk(cand: pd.DataFrame, debunk_s: pd.DataFrame | None) -> np.ndarray:
    if debunk_s is None or debunk_s.empty or cand.empty:
        return np.zeros(len(cand), dtype=np.float64)
    db = debunk_s.copy()
    if "debunk_penalty" not in db.columns:
        return np.zeros(len(cand), dtype=np.float64)
    db["debunk_penalty"] = pd.to_numeric(db["debunk_penalty"], errors="coerce").fillna(0.0).clip(0.0, 40.0)
    db_exact = db[db["l1_id"] != "ALL"].groupby(["code6", "l1_id"], as_index=False)["debunk_penalty"].max()
    db_all = db[db["l1_id"] == "ALL"].groupby("code6", as_index=False)["debunk_penalty"].max().rename(
        columns={"debunk_penalty": "_db_all"}
    )
    m = cand[["code6", "l1_id"]].merge(db_exact, on=["code6", "l1_id"], how="left")
    m = m.merge(db_all, on="code6", how="left")
    pen = np.maximum(m["debunk_penalty"].fillna(0.0).to_numpy(dtype=np.float64),
                     0.5 * m["_db_all"].fillna(0.0).to_numpy(dtype=np.float64))
    return np.clip(pen, 0.0, 40.0)


def _collapse_same_l1_override_assignments(asgn: list[dict[str, Any]], l2_to_l1: dict[str, str], l1_default_l2: dict[str, str]) -> list[dict[str, Any]]:
    """Ensure unique l1_id per stock in pit_5y while preserving highest-weight l2_id and summed weight."""
    by_l1: dict[str, dict[str, Any]] = {}
    for a in asgn:
        l1 = str(a.get("l1_id") or "")
        l2 = str(a.get("l2_id") or "")
        if l1 not in l1_default_l2 and l2 in l2_to_l1:
            l1 = l2_to_l1[l2]
        if l1 not in l1_default_l2:
            continue
        if l2 not in l2_to_l1 or l2_to_l1[l2] != l1:
            l2 = l1_default_l2[l1]
        w = float(a.get("weight", 0.0) or 0.0)
        th = str(a.get("tier_hint") or "")
        if l1 not in by_l1:
            by_l1[l1] = {"l1_id": l1, "l2_id": l2, "weight": w, "tier_hint": th, "_best_w": w}
        else:
            by_l1[l1]["weight"] += w
            if w > by_l1[l1]["_best_w"]:
                by_l1[l1]["l2_id"] = l2
                by_l1[l1]["_best_w"] = w
            if TIER_ORDER.get(th, 9) < TIER_ORDER.get(by_l1[l1]["tier_hint"], 9):
                by_l1[l1]["tier_hint"] = th
    items = sorted(by_l1.values(), key=lambda x: (-x["weight"], x["l1_id"]))[:3]
    tot = sum(x["weight"] for x in items)
    if tot > 0:
        for x in items:
            x["weight"] = x["weight"] / tot
    return items



def fuse_single_slice(
    as_of_date: str,
    univ_df: pd.DataFrame,
    p1_s: pd.DataFrame | None,
    p2_s: pd.DataFrame | None,
    p3_s: pd.DataFrame | None,
    p4_s: pd.DataFrame | None,
    c3d_s: pd.DataFrame | None,
    debunk_s: pd.DataFrame | None,
    overrides_all: dict[str, dict[str, Any]],
    sw_map: dict[str, tuple[str, str, str]],
    tax: dict[str, Any],
    override_cutoff_date: str | None = None,
    explosive_codes: set[str] | None = None,
) -> pd.DataFrame:
    """Fuse all 4 pillars + 3D cross-corr + active overrides for ONE strict PIT slice."""
    l1_names = tax["l1_names"]
    l2_names = tax["l2_names"]
    l2_to_l1 = tax["l2_to_l1"]
    l1_default_l2 = tax["l1_default_l2"]
    valid_codes = set(univ_df["code6"].tolist())

    p1 = _prep_pillar(p1_s, ["fund_score", "mainop_hit_score", "ir_qa_decay_score", "zsxq_score", "fund_share"], valid_codes, l2_to_l1, l1_default_l2)
    p2 = _prep_pillar(p2_s, ["sell_score", "sell_share"], valid_codes, l2_to_l1, l1_default_l2)
    p3 = _prep_pillar(p3_s, ["hot_score", "hot_share"], valid_codes, l2_to_l1, l1_default_l2)
    p4_cols = ["tape_score", "up_mean_ret", "up_mean_ex", "up_win_ex", "up_ge5_cnt", "corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr"]
    p4 = _prep_pillar(p4_s, p4_cols, valid_codes, l2_to_l1, l1_default_l2)
    c3d_cols = ["corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr", "up_follow_score", "pure_tape_discovery_flag"]
    c3d = _prep_pillar(c3d_s, c3d_cols, valid_codes, l2_to_l1, l1_default_l2).rename(
        columns={c: f"c3d_{c}" for c in c3d_cols}
    )

    # Outer join all candidates on (code6, l1_id, l2_id)
    frames = [f[["code6", "l1_id", "l2_id"]] for f in (p1, p2, p3, p4, c3d) if not f.empty]
    ov_cut = override_cutoff_date or as_of_date
    active_ovs = {
        c: rec for c, rec in overrides_all.items()
        if c in valid_codes and rec.get("effective_date", "9999-12-31") <= ov_cut
    }
    ov_pin_rows = []
    for c, rec in active_ovs.items():
        if rec.get("action") == "pin_mainlines" or rec.get("assignments"):
            for a in _collapse_same_l1_override_assignments(rec.get("assignments", []), l2_to_l1, l1_default_l2):
                ov_pin_rows.append((c, a["l1_id"], a["l2_id"]))
    if ov_pin_rows:
        frames.append(pd.DataFrame(ov_pin_rows, columns=["code6", "l1_id", "l2_id"]))

    if frames:
        cand = pd.concat(frames, ignore_index=True).drop_duplicates(["code6", "l1_id", "l2_id"])
    else:
        cand = pd.DataFrame(columns=["code6", "l1_id", "l2_id"])

    for df_part in (p1, p2, p3, p4, c3d):
        if not df_part.empty:
            cand = cand.merge(df_part, on=["code6", "l1_id", "l2_id"], how="left")
    for col in ("fund_score", "sell_score", "hot_score", "tape_score", "up_mean_ret", "up_mean_ex",
                "up_win_ex", "up_ge5_cnt", "corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr",
                "c3d_corr_1m", "c3d_corr_3m", "c3d_corr_6m", "c3d_corr_1y", "c3d_peak_20d_corr",
                "c3d_up_follow_score"):
        if col not in cand.columns:
            cand[col] = 0.0
    if "c3d_pure_tape_discovery_flag" not in cand.columns:
        cand["c3d_pure_tape_discovery_flag"] = False

    # Fill tape metrics from 3D cross-corr where P4 was absent
    has_p4 = cand["tape_score"].notna() & (cand["tape_score"].fillna(0.0) > 0.0)
    for mcol in ("corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr"):
        cand[mcol] = cand[mcol].where(cand[mcol].notna(), cand[f"c3d_{mcol}"]).fillna(0.0).astype(np.float64)
    c3d_tape_fallback = np.clip(
        0.55 * cand["c3d_up_follow_score"].fillna(0.0)
        + 45.0 * np.clip(cand[["corr_1m", "corr_3m", "corr_6m"]].max(axis=1), 0.0, 1.0),
        0.0, 100.0,
    )
    cand["tape_score"] = np.where(has_p4, cand["tape_score"].fillna(0.0), np.maximum(cand["tape_score"].fillna(0.0), c3d_tape_fallback))
    for col in ("fund_score", "sell_score", "hot_score", "up_mean_ret", "up_mean_ex", "up_win_ex", "up_ge5_cnt"):
        cand[col] = cand[col].fillna(0.0).astype(np.float64)
    cand["pure_tape_discovery_flag"] = cand["c3d_pure_tape_discovery_flag"].map(
        lambda x: bool(x) if pd.notna(x) else False
    ).astype(bool)

    # Same-L1 sibling reinforcement so a broad L1 broker report supports the stock's exact L2
    if not cand.empty:
        l1_max = cand.groupby(["code6", "l1_id"], as_index=False)[
            ["fund_score", "sell_score", "hot_score", "tape_score"]
        ].max().rename(columns={
            "fund_score": "_m_f", "sell_score": "_m_s", "hot_score": "_m_h", "tape_score": "_m_t"
        })
        cand = cand.merge(l1_max, on=["code6", "l1_id"], how="left")
        cand["_exact_key"] = (
            0.45 * cand["fund_score"] + 0.25 * cand["sell_score"] + 0.30 * cand["hot_score"]
            + 0.55 * cand["tape_score"] + 15.0 * np.clip(cand["corr_3m"], 0.0, 1.0)
        )
        # Mark pinned override (code6, l1_id, l2_id) so its L2 always wins collapse
        pin_set = set(ov_pin_rows)
        cand["_is_pin_l2"] = [1 if (c, l1, l2) in pin_set else 0 for c, l1, l2 in zip(cand["code6"], cand["l1_id"], cand["l2_id"])]
        # Backfill sibling tape metrics from highest-tape row in same (code6, l1_id) when exact L2 had no tape
        t_metric_cols = ["up_mean_ret", "up_mean_ex", "up_win_ex", "up_ge5_cnt",
                         "corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr"]
        best_tape_l1 = (
            cand.sort_values(["code6", "l1_id", "tape_score", "corr_3m", "l2_id"], ascending=[True, True, False, False, True])
            .drop_duplicates(["code6", "l1_id"], keep="first")[["code6", "l1_id"] + t_metric_cols]
            .rename(columns={c: f"_bt_{c}" for c in t_metric_cols})
        )
        cand = cand.merge(best_tape_l1, on=["code6", "l1_id"], how="left")
        no_exact_tape = cand["tape_score"] <= 0.0
        for mc in t_metric_cols:
            cand[mc] = np.where(no_exact_tape, cand[f"_bt_{mc}"].fillna(0.0), cand[mc])
        cand["fund_score"] = np.maximum(cand["fund_score"], 0.72 * cand["_m_f"])
        cand["sell_score"] = np.maximum(cand["sell_score"], 0.72 * cand["_m_s"])
        cand["hot_score"] = np.maximum(cand["hot_score"], 0.72 * cand["_m_h"])
        cand["tape_score"] = np.maximum(cand["tape_score"], 0.85 * cand["_m_t"])
        cand = cand.sort_values(
            ["code6", "l1_id", "_is_pin_l2", "_exact_key", "l2_id"],
            ascending=[True, True, False, False, True],
        ).drop_duplicates(["code6", "l1_id"], keep="first").reset_index(drop=True)

    # Compute debunk_penalty & chain_score (anti-large-cap & anti-stray-tag)
    cand["debunk_penalty"] = _merge_debunk(cand, debunk_s)
    f = cand["fund_score"].to_numpy(dtype=np.float64)
    s = cand["sell_score"].to_numpy(dtype=np.float64)
    h_raw = cand["hot_score"].to_numpy(dtype=np.float64)
    # Point-wise calibration of P3 hot_score (keeps <=5 noise low, aligns top-10%/1% to 21..100 scale)
    h = np.clip(np.where(h_raw <= 5.0, h_raw * 1.2, 6.0 + 1.35 * (h_raw - 5.0)), 0.0, 100.0)
    w_mean = 0.45 * f + 0.25 * s + 0.30 * h
    top_sig = np.maximum.reduce([f, 0.90 * h, 0.85 * s])
    n_act = (f >= 20.0).astype(np.int8) + (s >= 20.0).astype(np.int8) + (h >= 20.0).astype(np.int8)
    corr_bonus = np.where(n_act >= 3, 12.0, np.where(n_act == 2, 6.0, 0.0))
    raw_chain = 0.55 * w_mean + 0.45 * top_sig + corr_bonus

    cand["_raw_chain"] = raw_chain
    if not cand.empty:
        tot_chain_stock = cand.groupby("code6")["_raw_chain"].transform("sum").to_numpy(dtype=np.float64)
        share = np.where(tot_chain_stock > 1e-6, raw_chain / np.maximum(tot_chain_stock, 1e-6), 0.0)
        damp = np.where(share < 0.12, 0.45 + 4.5 * share, 1.0)
        raw_chain = raw_chain * damp
    cand["chain_score"] = np.clip(raw_chain - cand["debunk_penalty"].to_numpy(dtype=np.float64), 0.0, 100.0)

    # Record strictly PIT dragon_decouple_flag & launch_l1_id BEFORE exclude_l1 erases launch origin
    # True decoupled dragon: extreme 60d rally (surge>=80% or >=4 limit-ups), currently decoupled from ALL tracks
    # (max corr_1m <= 0.35), and dropped >=0.35 from a real launch track (chain>=15, peak_20d_corr>=0.50).
    exp_set = explosive_codes or set()
    decouple_launch_map: dict[str, str] = {}
    if exp_set and not cand.empty:
        max_c1_by_code = cand.groupby("code6")["corr_1m"].transform("max")
        exp_cand = cand[
            cand["code6"].isin(exp_set)
            & (max_c1_by_code <= 0.35)
            & (cand["chain_score"] >= 15.0)
            & (cand["peak_20d_corr"] >= 0.50)
            & ((cand["peak_20d_corr"] - cand["corr_1m"]) >= 0.35)
            & (cand["corr_1m"] <= 0.25)
        ]
        if not exp_cand.empty:
            best_launch = exp_cand.sort_values(
                ["code6", "peak_20d_corr", "chain_score", "l1_id"],
                ascending=[True, False, False, True],
            ).drop_duplicates("code6", keep="first")
            decouple_launch_map = dict(zip(best_launch["code6"], best_launch["l1_id"]))

    # Apply active overrides (strictly effective_date <= ov_cut)
    cand["_ov_flag"] = 0
    cand["_ov_pinned"] = 0
    cand["_ov_weight"] = np.nan
    cand["_ov_tier"] = ""
    cand["_ov_demoted"] = False
    if active_ovs and not cand.empty:
        excl_pairs: set[tuple[str, str]] = set()
        demote_pairs: set[tuple[str, str]] = set()
        pin_meta: dict[tuple[str, str], tuple[float, str]] = {}
        for c, rec in active_ovs.items():
            for l1 in rec.get("exclude_l1", []):
                excl_pairs.add((c, str(l1)))
            for l1 in rec.get("demote_l1", []):
                demote_pairs.add((c, str(l1)))
            for a in _collapse_same_l1_override_assignments(rec.get("assignments", []), l2_to_l1, l1_default_l2):
                pin_meta[(c, a["l1_id"])] = (float(a["weight"]), str(a.get("tier_hint") or ""))
        if excl_pairs:
            keep_mask = [(c, l1) not in excl_pairs for c, l1 in zip(cand["code6"], cand["l1_id"])]
            cand = cand[keep_mask].reset_index(drop=True)
        for idx, (c, l1) in enumerate(zip(cand["code6"], cand["l1_id"])):
            if (c, l1) in demote_pairs:
                cand.at[idx, "_ov_demoted"] = True
                cand.at[idx, "_ov_flag"] = 1
                cand.at[idx, "chain_score"] = min(float(cand.at[idx, "chain_score"]), 40.0)
            if (c, l1) in pin_meta:
                w, th = pin_meta[(c, l1)]
                cand.at[idx, "_ov_pinned"] = 1
                cand.at[idx, "_ov_flag"] = 1
                cand.at[idx, "_ov_weight"] = w
                cand.at[idx, "_ov_tier"] = th
                floor_c = 82.0 if th == "T1_双硬核核心" else (66.0 if th == "T2_中军与新切活票" else 42.0)
                cand.at[idx, "chain_score"] = max(float(cand.at[idx, "chain_score"]), floor_c)

    # Dual-dimension resonance total_score (strictly requires chain + tape resonance; zero chain cannot hijack #2!)
    ch = cand["chain_score"].to_numpy(dtype=np.float64)
    tp = cand["tape_score"].to_numpy(dtype=np.float64)
    dbp = cand["debunk_penalty"].to_numpy(dtype=np.float64)
    arith = 0.50 * ch + 0.50 * tp
    geom = np.sqrt(np.maximum(ch, 0.0) * np.maximum(tp, 0.0))
    tot = 0.40 * arith + 0.60 * geom
    tot = np.where(dbp >= 20.0, np.maximum(0.0, tot - 0.50 * dbp), tot)
    dem = cand["_ov_demoted"].to_numpy(dtype=bool)
    tot = np.where(dem, np.minimum(tot, 42.0), tot)
    ov_t = cand["_ov_tier"].to_numpy()
    pin_t1 = (cand["_ov_pinned"].to_numpy() == 1) & (ov_t == "T1_双硬核核心")
    tot = np.where(pin_t1, np.maximum(tot, 0.55 * ch + 0.45 * np.maximum(tp, 60.0)), tot)
    pin_t2 = (cand["_ov_pinned"].to_numpy() == 1) & (ov_t == "T2_中军与新切活票")
    tot = np.where(pin_t2, np.maximum(tot, 0.50 * ch + 0.50 * np.maximum(tp, 48.0)), tot)
    cand["total_score"] = np.clip(tot, 0.0, 100.0)

    # Ensure 100% active universe coverage via strictly-PIT SW fallback
    covered_codes = set(cand["code6"].unique()) if not cand.empty else set()
    missing_codes = [c for c in univ_df["code6"].tolist() if c not in covered_codes]
    if missing_codes:
        fb_rows = []
        for c in missing_codes:
            l1, l2 = sw_to_fallback_pair(sw_map.get(c))
            fb_rows.append({
                "code6": c, "l1_id": l1, "l2_id": l2,
                "fund_score": 0.0, "sell_score": 0.0, "hot_score": 0.0,
                "chain_score": 6.0, "tape_score": 0.0, "debunk_penalty": 0.0,
                "up_mean_ret": 0.0, "up_mean_ex": 0.0, "up_win_ex": 0.0, "up_ge5_cnt": 0.0,
                "corr_1m": 0.0, "corr_3m": 0.0, "corr_6m": 0.0, "corr_1y": 0.0, "peak_20d_corr": 0.0,
                "pure_tape_discovery_flag": False, "total_score": 3.0,
                "_ov_flag": 0, "_ov_pinned": 0, "_ov_weight": np.nan, "_ov_tier": "", "_ov_demoted": False,
            })
        cand = pd.concat([cand, pd.DataFrame(fb_rows)], ignore_index=True)

    # Select Top 1..3 mainlines per stock (multi-mainline / 50-50 preserved)
    pin_only_codes = {
        c for c, rec in active_ovs.items()
        if rec.get("action") == "pin_mainlines" and rec.get("assignments")
    }
    cand["_ov_sort_w"] = cand["_ov_weight"].fillna(-1.0)
    cand = cand.sort_values(
        ["code6", "_ov_pinned", "_ov_sort_w", "total_score", "chain_score", "tape_score", "l1_id"],
        ascending=[True, False, False, False, False, False, True],
    ).reset_index(drop=True)
    cand["_rk"] = cand.groupby("code6").cumcount() + 1
    top1_score = cand.groupby("code6")["total_score"].transform("first")
    in_pin_only = cand["code6"].isin(pin_only_codes)
    keep = np.where(
        in_pin_only,
        cand["_ov_pinned"] == 1,
        (
            (cand["_rk"] == 1)
            | (cand["_ov_pinned"] == 1)
            | ((cand["_rk"] == 2) & (cand["chain_score"] >= 18.0) & (cand["total_score"] >= np.maximum(26.0, 0.50 * top1_score)))
            | ((cand["_rk"] == 3) & (cand["chain_score"] >= 22.0) & (cand["total_score"] >= np.maximum(32.0, 0.60 * top1_score)))
        ),
    )
    out = cand[keep & (cand["_rk"] <= 3)].copy().reset_index(drop=True)
    out["stock_ml_rank"] = (out.groupby("code6").cumcount() + 1).astype(np.int8)

    # Exact stock_ml_weight summing strictly to 1.0 per (as_of_date, code6)
    weights = np.zeros(len(out), dtype=np.float64)
    for _, grp_idx in out.groupby("code6", sort=False).groups.items():
        idxs = list(grp_idx)
        ov_ws = out.loc[idxs, "_ov_weight"].to_numpy(dtype=np.float64)
        if np.all(np.isfinite(ov_ws)) and ov_ws.sum() > 0:
            raw_w = ov_ws / ov_ws.sum()
        else:
            sc = np.maximum(out.loc[idxs, "total_score"].to_numpy(dtype=np.float64), 1.0)
            p = np.power(sc, 1.5)
            raw_w = p / p.sum()
        rw = np.round(raw_w, 4)
        if len(rw) == 1:
            rw[0] = 1.0
        else:
            rw[0] = np.round(1.0 - rw[1:].sum(), 4)
        weights[idxs] = rw
    out["stock_ml_weight"] = weights.astype(np.float32)

    # Assign core_tier (strict dual-dimension core classification)
    o_ch = out["chain_score"].to_numpy(dtype=np.float64)
    o_tp = out["tape_score"].to_numpy(dtype=np.float64)
    o_tot = out["total_score"].to_numpy(dtype=np.float64)
    o_db = out["debunk_penalty"].to_numpy(dtype=np.float64)
    o_disc = out["pure_tape_discovery_flag"].to_numpy(dtype=bool)
    o_dem = out["_ov_demoted"].to_numpy(dtype=bool)
    o_pin = out["_ov_pinned"].to_numpy() == 1
    o_ovt = out["_ov_tier"].to_numpy()

    is_t1 = (
        (~o_dem) & (o_db < 20.0) & (
            ((o_ch >= 58.0) & (o_tp >= 58.0) & (o_tot >= 62.0))
            | (o_pin & (o_ovt == "T1_双硬核核心"))
        )
    )
    is_t2 = (~is_t1) & (~o_dem) & (
        (o_tot >= 45.0)
        | ((o_ch >= 45.0) & (o_tp >= 40.0))
        | (o_disc & (o_tp >= 70.0) & (o_db < 15.0))
        | (o_pin & (o_ovt == "T2_中军与新切活票"))
    )
    is_t3 = (~is_t1) & (~is_t2) & (
        (o_tot >= 25.0) | (o_ch >= 30.0) | (o_tp >= 45.0) | (o_dem & (o_tot >= 20.0))
    )
    out["core_tier"] = np.where(
        is_t1, "T1_双硬核核心",
        np.where(is_t2, "T2_中军与新切活票", np.where(is_t3, "T3_弱共振慢票", "T4_边缘观察"))
    )

    # Deterministic contiguous ranks within L1 and L2 (zero ties, zero gaps)
    out = out.sort_values(
        ["l1_id", "total_score", "chain_score", "tape_score", "code6"],
        ascending=[True, False, False, False, True],
    ).reset_index(drop=True)
    out["rank_in_l1"] = (out.groupby("l1_id").cumcount() + 1).astype(np.int32)
    l1_cnt = out.groupby("l1_id")["code6"].transform("count").to_numpy(dtype=np.float64)
    rk_num = out["rank_in_l1"].to_numpy(dtype=np.float64) - 1.0
    denom = np.where(l1_cnt > 1.0, l1_cnt - 1.0, 1.0)
    out["pct_rank_in_l1"] = np.where(l1_cnt > 1.0, 1.0 - rk_num / denom, 1.0).astype(np.float32)

    out = out.sort_values(
        ["l2_id", "total_score", "chain_score", "tape_score", "code6"],
        ascending=[True, False, False, False, True],
    ).reset_index(drop=True)
    out["rank_in_l2"] = (out.groupby("l2_id").cumcount() + 1).astype(np.int32)

    # Attach universe metadata & names
    out = out.merge(univ_df[["code6", "name", "is_delisted"]], on="code6", how="left")
    out["name"] = out["name"].fillna(out["code6"]).astype(str)
    out["is_delisted"] = out["is_delisted"].fillna(False).astype(bool)
    out["as_of_date"] = as_of_date
    out["l1_name"] = out["l1_id"].map(l1_names).fillna(out["l1_id"]).astype(str)
    out["l2_name"] = out["l2_id"].map(l2_names).fillna(out["l2_id"]).astype(str)

    # Compact source_breakdown JSON string
    out["source_breakdown"] = [
        f'{{"fund":{rf:.1f},"sell":{rs:.1f},"hot":{rh:.1f},"tape":{rt:.1f},"override":{int(ov)}}}'
        for rf, rs, rh, rt, ov in zip(
            out["fund_score"], out["sell_score"], out["hot_score"], out["tape_score"], out["_ov_flag"]
        )
    ]

    # Enforce strict dtypes & column order
    for fc in ("chain_score", "debunk_penalty", "tape_score", "up_mean_ret", "up_mean_ex",
               "up_win_ex", "corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr", "total_score"):
        out[fc] = out[fc].astype(np.float32)
    out["up_ge5_cnt"] = np.clip(np.round(out["up_ge5_cnt"]), 0, 32000).astype(np.int16)
    out["pure_tape_discovery_flag"] = out["pure_tape_discovery_flag"].astype(bool)
    out["launch_l1_id"] = out["code6"].map(decouple_launch_map).fillna("").astype(str)
    out["dragon_decouple_flag"] = (out["launch_l1_id"] != "").astype(bool)

    cols = [
        "as_of_date", "code6", "name", "is_delisted", "l1_id", "l1_name", "l2_id", "l2_name",
        "chain_score", "debunk_penalty", "tape_score",
        "up_mean_ret", "up_mean_ex", "up_win_ex", "up_ge5_cnt",
        "corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr", "pure_tape_discovery_flag",
        "dragon_decouple_flag", "launch_l1_id",
        "total_score", "rank_in_l1", "rank_in_l2", "pct_rank_in_l1",
        "stock_ml_rank", "stock_ml_weight", "core_tier", "source_breakdown",
    ]
    return out[cols].sort_values(["code6", "stock_ml_rank"]).reset_index(drop=True)



def compute_shifts_backward(slices: list[pd.DataFrame], as_of_dates: list[str]) -> pd.DataFrame:
    """Attach strictly backward-looking shift_vs_3m and shift_vs_1y (zero look-ahead)."""
    score_maps: list[dict[tuple[str, str], float]] = []
    for df in slices:
        m = dict(zip(zip(df["code6"], df["l1_id"]), df["total_score"].astype(float)))
        score_maps.append(m)

    out_frames: list[pd.DataFrame] = []
    for i, df in enumerate(slices):
        prev_3m = score_maps[i - 3] if i >= 3 else {}
        prev_1y = score_maps[i - 12] if i >= 12 else {}
        keys = list(zip(df["code6"], df["l1_id"]))
        tot = df["total_score"].to_numpy(dtype=np.float64)
        s3 = np.array([t - prev_3m.get(k, 0.0) if i >= 3 else 0.0 for k, t in zip(keys, tot)], dtype=np.float32)
        s1 = np.array([t - prev_1y.get(k, 0.0) if i >= 12 else 0.0 for k, t in zip(keys, tot)], dtype=np.float32)
        d = df.copy()
        d["shift_vs_3m"] = s3
        d["shift_vs_1y"] = s1
        out_frames.append(d)

    full = pd.concat(out_frames, ignore_index=True)
    final_cols = [
        "as_of_date", "code6", "name", "is_delisted", "l1_id", "l1_name", "l2_id", "l2_name",
        "chain_score", "debunk_penalty", "tape_score",
        "up_mean_ret", "up_mean_ex", "up_win_ex", "up_ge5_cnt",
        "corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr", "pure_tape_discovery_flag",
        "dragon_decouple_flag", "launch_l1_id",
        "total_score", "rank_in_l1", "rank_in_l2", "pct_rank_in_l1",
        "stock_ml_rank", "stock_ml_weight", "core_tier",
        "shift_vs_3m", "shift_vs_1y", "source_breakdown",
    ]
    return full[final_cols]


def load_deep_l2_clusters(work_dir: Path, tax: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Merge the 3 2026 live deep_l2 JSONs (NEVER used in pit_5y!)."""
    files = [
        work_dir / "deep_l2_tech_ai_2026.json",
        work_dir / "deep_l2_mfg_space_2026.json",
        work_dir / "deep_l2_cyc_cons_2026.json",
    ]
    l2_to_l1 = tax["l2_to_l1"]
    l1_default_l2 = tax["l1_default_l2"]
    merged: dict[str, dict[str, Any]] = {}
    for fp in files:
        if not fp.exists():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        stocks = raw.get("stocks", {})
        cluster = str(raw.get("cluster") or fp.stem)
        for k, rec in stocks.items():
            c6 = normalize_code6(rec.get("code6") or k)
            if not c6:
                continue
            asgns = []
            for a in rec.get("mainline_assignments", []):
                l1 = str(a.get("l1_id") or "")
                l2 = str(a.get("l2_id") or "")
                if l1 not in l1_default_l2 and l2 in l2_to_l1:
                    l1 = l2_to_l1[l2]
                if l1 not in l1_default_l2:
                    continue
                if l2 not in l2_to_l1 or l2_to_l1[l2] != l1:
                    l2 = l1_default_l2[l1]
                asgns.append({"l1_id": l1, "l2_id": l2, "weight": float(a.get("weight", 0.5) or 0.5)})
            if c6 not in merged:
                merged[c6] = {
                    "code6": c6,
                    "name": str(rec.get("name") or ""),
                    "clusters": [cluster],
                    "mainline_assignments": asgns,
                    "scale_totals": dict(rec.get("scale_totals") or {}),
                    "mainline_biz_clue": str(rec.get("mainline_biz_clue") or ""),
                    "customers_suppliers_links": str(rec.get("customers_suppliers_links") or ""),
                    "exact_part_work": str(rec.get("exact_part_work") or ""),
                    "evidence_sources": list(rec.get("evidence_sources") or []),
                }
            else:
                cur = merged[c6]
                cur["clusters"].append(cluster)
                cur["mainline_assignments"].extend(asgns)
                for sk, sv in (rec.get("scale_totals") or {}).items():
                    if sv is not None and cur["scale_totals"].get(sk) is None:
                        cur["scale_totals"][sk] = sv
                for fk in ("mainline_biz_clue", "customers_suppliers_links", "exact_part_work"):
                    nv = str(rec.get(fk) or "").strip()
                    if nv and nv not in cur[fk]:
                        cur[fk] = (cur[fk] + "；" + nv).strip("；")
                cur["evidence_sources"] = sorted(set(cur["evidence_sources"]) | set(rec.get("evidence_sources") or []))
    # Deduplicate & normalize weights across clusters per schema_spec §3
    for c6, cur in merged.items():
        cur["mainline_assignments"] = _collapse_same_l1_override_assignments(
            cur["mainline_assignments"], l2_to_l1, l1_default_l2
        )
    return merged



def load_scale_totals_all() -> dict[str, dict[str, float | None]]:
    """Extract ONLY 2025 FY & 2026 Q3 total revenue and net profit (zero valuation ratios!)."""
    df = pd.read_parquet(
        FUNDAMENTALS_PATH,
        columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT"],
    )
    df["code6"] = df["SECURITY_CODE"].astype(str).str.slice(0, 6).str.zfill(6)
    df["rd"] = pd.to_datetime(df["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    df = df[df["rd"].isin(["2025-12-31", "2026-09-30"])].sort_values("NOTICE_DATE")
    df = df.drop_duplicates(["code6", "rd"], keep="last")
    out: dict[str, dict[str, float | None]] = {}
    for c6, rd, rev, np_v in zip(df["code6"], df["rd"], df["TOTAL_OPERATE_INCOME"], df["PARENT_NETPROFIT"]):
        rec = out.setdefault(c6, {"rev_2025_yi": None, "np_2025_yi": None, "rev_2026q3_yi": None, "np_2026q3_yi": None})
        rv = round(float(rev) / 1e8, 2) if pd.notna(rev) else None
        nv = round(float(np_v) / 1e8, 2) if pd.notna(np_v) else None
        if rd == "2025-12-31":
            rec["rev_2025_yi"] = rv
            rec["np_2025_yi"] = nv
        elif rd == "2026-09-30":
            rec["rev_2026q3_yi"] = rv
            rec["np_2026q3_yi"] = nv
    return out


def load_mainop_summary_all() -> dict[str, str]:
    """Latest non-financial mainop product names per stock (zero gross_margin)."""
    df = pd.read_parquet(
        CONCEPT_BIZ_PATH,
        columns=["record_type", "report_date", "code", "item_name", "revenue_pct", "mainop_type"],
    )
    df = df[df["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    if df.empty:
        return {}
    df["code6"] = df["code"].astype(str).str.slice(0, 6).str.zfill(6)
    df["rd"] = df["report_date"].astype(str).str.slice(0, 10)
    latest_rd = df.groupby("code6")["rd"].transform("max")
    df = df[df["rd"] == latest_rd].copy()
    # Prefer product breakdown (mainop_type == '2' or non-region)
    df["_is_prod"] = df["mainop_type"].astype(str).isin(["2", "产品", "分产品"]).astype(int)
    df["_pct"] = pd.to_numeric(df["revenue_pct"], errors="coerce").fillna(0.0)
    df = df.sort_values(["code6", "_is_prod", "_pct"], ascending=[True, False, False])
    out: dict[str, str] = {}
    for c6, g in df.groupby("code6", sort=False):
        items = []
        for it, pct in zip(g["item_name"].dropna().astype(str), g["_pct"]):
            s = it.strip()
            if not s or s in ("其他", "其他业务", "合计", "境内", "境外", "国内", "国外"):
                continue
            items.append(f"{s}({pct:.0f}%)" if pct >= 3.0 else s)
            if len(items) >= 4:
                break
        if items:
            out[c6] = "、".join(items)
    return out


def load_recent_kpl_plates(last_n_days: int = 60) -> dict[str, list[tuple[str, int]]]:
    """Read last N trading days from kpl_plates JSONL for diff comparison only."""
    if not KPL_JSONL_PATH.exists():
        return {}
    lines = KPL_JSONL_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
    recent = [ln for ln in lines if ln.strip()][-last_n_days:]
    cnt: dict[str, Counter[str]] = defaultdict(Counter)
    for ln in recent:
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        for p in obj.get("plates", []):
            pname = str(p.get("plate") or "").strip()
            if not pname or pname in ("新股与次新股", "ST板块", "昨日涨停", "昨日连板"):
                continue
            for st in p.get("stocks", []):
                if isinstance(st, list) and st:
                    c6 = normalize_code6(st[0])
                    if c6:
                        cnt[c6][pname] += 1
    return {c6: ctr.most_common(4) for c6, ctr in cnt.items()}


def load_subsector_kb_nonfin() -> dict[str, dict[str, Any]]:
    if not SUBSECTOR_KB_PATH.exists():
        return {}
    raw = json.loads(SUBSECTOR_KB_PATH.read_text(encoding="utf-8"))
    return raw.get("stocks", {}) if isinstance(raw, dict) else {}



def _apply_live_overrides_and_deep_l2(
    latest_df: pd.DataFrame,
    active_codes: list[str],
    latest_names: dict[str, str],
    overrides_all: dict[str, dict[str, Any]],
    deep_l2: dict[str, dict[str, Any]],
    sw_latest: dict[str, tuple[str, str, str]],
    tax: dict[str, Any],
    c3d_latest: pd.DataFrame | None = None,
    p4_latest: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Overlay full 2026-12-14 Buwen overrides & 3 deep_l2 clusters onto latest active slice."""
    l1_names, l2_names = tax["l1_names"], tax["l2_names"]
    l2_to_l1, l1_default_l2 = tax["l2_to_l1"], tax["l1_default_l2"]
    active_set = set(active_codes)
    df = latest_df[latest_df["code6"].isin(active_set)].copy()

    # Build complete tape metric lookup per (code6, l1_id): c3d -> p4 -> pit latest
    tape_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    if c3d_latest is not None and not c3d_latest.empty:
        for rec in c3d_latest.to_dict("records"):
            key = (str(rec.get("code6", "")).zfill(6), str(rec.get("l1_id", "")))
            uf = float(rec.get("up_follow_score", 0.0) or 0.0)
            c_max = max(float(rec.get(k, 0.0) or 0.0) for k in ("corr_1m", "corr_3m", "corr_6m"))
            ts_est = min(100.0, max(0.0, 0.55 * uf + 45.0 * max(0.0, min(1.0, c_max))))
            if key not in tape_lookup or ts_est > float(tape_lookup[key].get("tape_score", 0.0) or 0.0):
                tape_lookup[key] = {
                    "tape_score": ts_est,
                    "corr_1m": float(rec.get("corr_1m", 0.0) or 0.0),
                    "corr_3m": float(rec.get("corr_3m", 0.0) or 0.0),
                    "corr_6m": float(rec.get("corr_6m", 0.0) or 0.0),
                    "corr_1y": float(rec.get("corr_1y", 0.0) or 0.0),
                    "peak_20d_corr": float(rec.get("peak_20d_corr", 0.0) or 0.0),
                    "pure_tape_discovery_flag": bool(rec.get("pure_tape_discovery_flag", False)),
                }
    if p4_latest is not None and not p4_latest.empty:
        for rec in p4_latest.sort_values("tape_score", ascending=False).drop_duplicates(["code6", "l1_id"]).to_dict("records"):
            key = (str(rec.get("code6", "")).zfill(6), str(rec.get("l1_id", "")))
            tape_lookup[key] = {**tape_lookup.get(key, {}), **rec}
    for rec in df.to_dict("records"):
        tape_lookup[(rec["code6"], rec["l1_id"])] = rec

    rows_by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in df.to_dict("records"):
        rows_by_code[rec["code6"]].append(rec)

    out_rows: list[dict[str, Any]] = []
    for c6 in active_codes:
        cur = list(rows_by_code.get(c6, []))
        ov = overrides_all.get(c6)
        dl = deep_l2.get(c6)
        nm = (ov or {}).get("name") or (dl or {}).get("name") or latest_names.get(c6) or (cur[0]["name"] if cur else c6)

        if ov:
            excl = set(ov.get("exclude_l1") or [])
            dem = set(ov.get("demote_l1") or [])
            cur = [r for r in cur if r["l1_id"] not in excl]
            for r in cur:
                if r["l1_id"] in dem:
                    r["chain_score"] = min(float(r["chain_score"]), 40.0)
                    r["total_score"] = min(float(r["total_score"]), 42.0)
                    r["core_tier"] = "T3_弱共振慢票" if r["total_score"] >= 20.0 else "T4_边缘观察"
            asgns = _collapse_same_l1_override_assignments(ov.get("assignments", []), l2_to_l1, l1_default_l2)
            if ov.get("action") == "pin_mainlines" and asgns:
                pinned_rows = []
                for idx_a, a in enumerate(asgns, 1):
                    l1, l2 = a["l1_id"], a["l2_id"]
                    base = dict(tape_lookup.get((c6, l1), {}))
                    tp = float(base.get("tape_score", 0.0) or 0.0)
                    ch = float(base.get("chain_score", 0.0) or 0.0)
                    th = str(a.get("tier_hint") or "")
                    floor_c = 84.0 if th == "T1_双硬核核心" else (68.0 if th == "T2_中军与新切活票" else 42.0)
                    ch = max(ch, floor_c)
                    arith = 0.50 * ch + 0.50 * tp
                    geom = math.sqrt(max(ch, 0.0) * max(tp, 0.0))
                    tot = 0.40 * arith + 0.60 * geom
                    if th == "T1_双硬核核心":
                        tot = max(tot, 0.55 * ch + 0.45 * max(tp, 62.0))
                    elif th == "T2_中军与新切活票":
                        tot = max(tot, 0.50 * ch + 0.50 * max(tp, 50.0))
                    tier = th if th in TIER_ORDER else ("T1_双硬核核心" if (ch >= 58 and tp >= 58 and tot >= 62) else "T2_中军与新切活票")
                    pinned_rows.append({
                        **base,
                        "code6": c6, "name": nm, "is_delisted": False,
                        "l1_id": l1, "l1_name": l1_names.get(l1, l1),
                        "l2_id": l2, "l2_name": l2_names.get(l2, l2),
                        "chain_score": round(min(ch, 100.0), 2),
                        "tape_score": round(tp, 2),
                        "total_score": round(min(tot, 100.0), 2),
                        "debunk_penalty": float(base.get("debunk_penalty", 0.0) or 0.0),
                        "up_mean_ret": float(base.get("up_mean_ret", 0.0) or 0.0),
                        "up_mean_ex": float(base.get("up_mean_ex", 0.0) or 0.0),
                        "up_win_ex": float(base.get("up_win_ex", 0.0) or 0.0),
                        "up_ge5_cnt": int(base.get("up_ge5_cnt", 0) or 0),
                        "corr_1m": float(base.get("corr_1m", 0.0) or 0.0),
                        "corr_3m": float(base.get("corr_3m", 0.0) or 0.0),
                        "corr_6m": float(base.get("corr_6m", 0.0) or 0.0),
                        "corr_1y": float(base.get("corr_1y", 0.0) or 0.0),
                        "peak_20d_corr": float(base.get("peak_20d_corr", 0.0) or 0.0),
                        "pure_tape_discovery_flag": bool(base.get("pure_tape_discovery_flag", False)),
                        "stock_ml_rank": idx_a,
                        "stock_ml_weight": round(float(a["weight"]), 4),
                        "core_tier": tier,
                        "shift_vs_3m": float(base.get("shift_vs_3m", 0.0) or 0.0),
                        "shift_vs_1y": float(base.get("shift_vs_1y", 0.0) or 0.0),
                        "source_breakdown": base.get("source_breakdown") or '{"fund":0,"sell":0,"hot":0,"tape":0,"override":1}',
                    })
                cur = pinned_rows
            elif asgns and not cur:
                a = asgns[0]
                l1, l2 = a["l1_id"], a["l2_id"]
                cur = [{
                    "code6": c6, "name": nm, "is_delisted": False,
                    "l1_id": l1, "l1_name": l1_names.get(l1, l1),
                    "l2_id": l2, "l2_name": l2_names.get(l2, l2),
                    "chain_score": 40.0, "tape_score": 0.0, "total_score": 20.0, "debunk_penalty": 0.0,
                    "up_mean_ret": 0.0, "up_mean_ex": 0.0, "up_win_ex": 0.0, "up_ge5_cnt": 0,
                    "corr_1m": 0.0, "corr_3m": 0.0, "corr_6m": 0.0, "corr_1y": 0.0, "peak_20d_corr": 0.0,
                    "pure_tape_discovery_flag": False, "stock_ml_rank": 1, "stock_ml_weight": 1.0,
                    "core_tier": str(a.get("tier_hint") or "T3_弱共振慢票"),
                    "shift_vs_3m": 0.0, "shift_vs_1y": 0.0,
                    "source_breakdown": '{"fund":0,"sell":0,"hot":0,"tape":0,"override":1}',
                }]
        elif dl and dl.get("mainline_assignments"):
            # For 1,240 curated deep_l2 2026 stocks (live_master ONLY, never pit_5y), align verified L1/L2 & weights
            dl_rows = []
            for idx_d, a in enumerate(dl["mainline_assignments"][:3], 1):
                l1, l2, w_d = a["l1_id"], a["l2_id"], float(a["weight"])
                base = dict(tape_lookup.get((c6, l1), {}))
                tp = float(base.get("tape_score", 0.0) or 0.0)
                # Gentle floor <= 55.0 so deep_l2 aligns L1/L2 without artificially inflating T2/T3 into T1
                ch = max(float(base.get("chain_score", 0.0) or 0.0), min(55.0, 12.0 + 43.0 * w_d))
                dbp = float(base.get("debunk_penalty", 0.0) or 0.0)
                arith = 0.50 * ch + 0.50 * tp
                geom = math.sqrt(max(ch, 0.0) * max(tp, 0.0))
                tot = max(0.0, min(100.0, 0.40 * arith + 0.60 * geom - (0.5 * dbp if dbp >= 20.0 else 0.0)))
                tier = (
                    "T1_双硬核核心" if (dbp < 20.0 and ch >= 58.0 and tp >= 58.0 and tot >= 62.0)
                    else ("T2_中军与新切活票" if (tot >= 45.0 or (ch >= 45.0 and tp >= 40.0))
                          else ("T3_弱共振慢票" if (tot >= 25.0 or ch >= 30.0 or tp >= 45.0) else "T4_边缘观察"))
                )
                dl_rows.append({
                    **base,
                    "code6": c6, "name": nm, "is_delisted": False,
                    "l1_id": l1, "l1_name": l1_names.get(l1, l1),
                    "l2_id": l2, "l2_name": l2_names.get(l2, l2),
                    "chain_score": round(min(ch, 100.0), 2), "tape_score": round(tp, 2),
                    "total_score": round(tot, 2), "debunk_penalty": round(dbp, 2),
                    "up_mean_ret": float(base.get("up_mean_ret", 0.0) or 0.0),
                    "up_mean_ex": float(base.get("up_mean_ex", 0.0) or 0.0),
                    "up_win_ex": float(base.get("up_win_ex", 0.0) or 0.0),
                    "up_ge5_cnt": int(base.get("up_ge5_cnt", 0) or 0),
                    "corr_1m": float(base.get("corr_1m", 0.0) or 0.0),
                    "corr_3m": float(base.get("corr_3m", 0.0) or 0.0),
                    "corr_6m": float(base.get("corr_6m", 0.0) or 0.0),
                    "corr_1y": float(base.get("corr_1y", 0.0) or 0.0),
                    "peak_20d_corr": float(base.get("peak_20d_corr", 0.0) or 0.0),
                    "pure_tape_discovery_flag": bool(base.get("pure_tape_discovery_flag", False)),
                    "stock_ml_rank": idx_d, "stock_ml_weight": round(w_d, 4), "core_tier": tier,
                    "shift_vs_3m": float(base.get("shift_vs_3m", 0.0) or 0.0),
                    "shift_vs_1y": float(base.get("shift_vs_1y", 0.0) or 0.0),
                    "source_breakdown": base.get("source_breakdown") or '{"fund":0,"sell":0,"hot":0,"tape":0,"override":0}',
                })
            if dl_rows:
                cur = dl_rows

        if not cur:
            l1, l2 = sw_to_fallback_pair(sw_latest.get(c6))
            cur = [{
                "code6": c6, "name": nm, "is_delisted": False,
                "l1_id": l1, "l1_name": l1_names.get(l1, l1),
                "l2_id": l2, "l2_name": l2_names.get(l2, l2),
                "chain_score": 6.0, "tape_score": 0.0, "total_score": 3.0, "debunk_penalty": 0.0,
                "up_mean_ret": 0.0, "up_mean_ex": 0.0, "up_win_ex": 0.0, "up_ge5_cnt": 0,
                "corr_1m": 0.0, "corr_3m": 0.0, "corr_6m": 0.0, "corr_1y": 0.0, "peak_20d_corr": 0.0,
                "pure_tape_discovery_flag": False, "stock_ml_rank": 1, "stock_ml_weight": 1.0,
                "core_tier": "T4_边缘观察", "shift_vs_3m": 0.0, "shift_vs_1y": 0.0,
                "source_breakdown": '{"fund":0,"sell":0,"hot":0,"tape":0,"override":0}',
            }]
        # Re-normalize weights cleanly to sum == 1.0
        ws = [max(float(r.get("stock_ml_weight", 0.0) or 0.0), 0.0) for r in cur]
        s_w = sum(ws)
        if s_w <= 0:
            ws = [1.0 / len(cur)] * len(cur)
        else:
            ws = [round(w / s_w, 4) for w in ws]
        if len(ws) == 1:
            ws[0] = 1.0
        else:
            ws[0] = round(1.0 - sum(ws[1:]), 4)
        for i_r, r in enumerate(cur):
            r["name"] = nm
            r["stock_ml_rank"] = i_r + 1
            r["stock_ml_weight"] = ws[i_r]
            out_rows.append(r)

    res = pd.DataFrame(out_rows)
    res = res.sort_values(["l1_id", "total_score", "chain_score", "tape_score", "code6"], ascending=[True, False, False, False, True]).reset_index(drop=True)
    res["rank_in_l1"] = (res.groupby("l1_id").cumcount() + 1).astype(np.int32)
    res = res.sort_values(["l2_id", "total_score", "chain_score", "tape_score", "code6"], ascending=[True, False, False, False, True]).reset_index(drop=True)
    res["rank_in_l2"] = (res.groupby("l2_id").cumcount() + 1).astype(np.int32)
    return res



def _resolve_default_live_as_of(latest_pit_date: str) -> str:
    """Anchor live_as_of_date to a_daily.parquet max trading date (never wall-clock today())."""
    if DAILY_ACTIVE_PATH.exists():
        try:
            dmax = pd.to_datetime(pd.read_parquet(DAILY_ACTIVE_PATH, columns=["date"])["date"]).max()
            if pd.notna(dmax):
                return dmax.strftime("%Y-%m-%d")
        except Exception:
            pass
    return str(latest_pit_date)[:10]


def build_live_master(
    pit_df: pd.DataFrame,
    active_codes: list[str],
    latest_names: dict[str, str],
    overrides_all: dict[str, dict[str, Any]],
    deep_l2: dict[str, dict[str, Any]],
    sw_latest: dict[str, tuple[str, str, str]],
    c3d_latest: pd.DataFrame | None,
    tax: dict[str, Any],
    out_dir: Path,
    p4_latest: pd.DataFrame | None = None,
    live_as_of_date: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build 5,200+ active A-share live cognitive master (.parquet & .json)."""
    dates = sorted(pit_df["as_of_date"].unique())
    latest_date = dates[-1]
    live_as_of = str(live_as_of_date)[:10] if live_as_of_date else _resolve_default_live_as_of(latest_date)

    # Select 5-year milestone snapshots strictly from existing PIT dates
    def _pick_milestone(target_ym: str) -> str | None:
        cands = [d for d in dates if d[:7] <= target_ym]
        return cands[-1] if cands else None

    m_5y = _pick_milestone("2021-12") or dates[0]
    m_3y = _pick_milestone("2023-12")
    m_1y = _pick_milestone("2025-12")
    m_3m = dates[-4] if len(dates) >= 4 else dates[0]
    milestones = [("5年前(2021)", m_5y), ("3年前(2023)", m_3y), ("1年前(2025)", m_1y), ("3月前", m_3m)]

    ms_lookup: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for label, md in milestones:
        if not md:
            ms_lookup[label] = {}
            continue
        sub = pit_df[pit_df["as_of_date"] == md].sort_values(["code6", "stock_ml_rank"])
        dmap: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c6, l1n, l2n, w, ts, rk, ct in zip(
            sub["code6"], sub["l1_name"], sub["l2_name"], sub["stock_ml_weight"],
            sub["total_score"], sub["rank_in_l1"], sub["core_tier"],
        ):
            dmap[c6].append({
                "date": md, "l1_name": l1n, "l2_name": l2n,
                "weight": round(float(w), 3), "total_score": round(float(ts), 1),
                "rank_in_l1": int(rk), "core_tier": ct,
            })
        ms_lookup[label] = dmap

    # Track recent 3-month dragon decouple flags & launch_l1_id for live_master
    recent_decouple: dict[str, str] = {}
    if "dragon_decouple_flag" in pit_df.columns:
        rec_d = pit_df[pit_df["as_of_date"].isin(dates[-3:]) & (pit_df["dragon_decouple_flag"] == True)].sort_values("as_of_date")
        for c6_d, l1_d in zip(rec_d["code6"], rec_d["launch_l1_id"]):
            if l1_d:
                recent_decouple[str(c6_d)] = str(l1_d)

    latest_slice = pit_df[pit_df["as_of_date"] == latest_date].copy()
    live_rows_df = _apply_live_overrides_and_deep_l2(
        latest_slice, active_codes, latest_names, overrides_all, deep_l2, sw_latest, tax,
        c3d_latest=c3d_latest, p4_latest=p4_latest,
    )
    by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in live_rows_df.sort_values(["code6", "stock_ml_rank"]).to_dict("records"):
        by_code[rec["code6"]].append(rec)

    # Latest 3D cross-corr Top 5 tracks per stock
    c3d_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if c3d_latest is not None and not c3d_latest.empty:
        sub_c = c3d_latest.sort_values(["code6", "corr_rank_in_stock"] if "corr_rank_in_stock" in c3d_latest.columns else ["code6", "corr_3m"], ascending=[True, True])
        for rec in sub_c.to_dict("records"):
            c6 = str(rec["code6"]).zfill(6)
            if len(c3d_map[c6]) < 5:
                c3d_map[c6].append({
                    "l1_id": rec.get("l1_id", ""), "l1_name": rec.get("l1_name", ""),
                    "l2_id": rec.get("l2_id", ""), "l2_name": rec.get("l2_name", ""),
                    "corr_1m": round(float(rec.get("corr_1m", 0.0) or 0.0), 3),
                    "corr_3m": round(float(rec.get("corr_3m", 0.0) or 0.0), 3),
                    "corr_6m": round(float(rec.get("corr_6m", 0.0) or 0.0), 3),
                    "corr_1y": round(float(rec.get("corr_1y", 0.0) or 0.0), 3),
                    "peak_20d_corr": round(float(rec.get("peak_20d_corr", 0.0) or 0.0), 3),
                    "up_follow_score": round(float(rec.get("up_follow_score", 0.0) or 0.0), 1),
                    "pure_tape_discovery_flag": bool(rec.get("pure_tape_discovery_flag", False)),
                })

    scale_all = load_scale_totals_all()
    mainop_all = load_mainop_summary_all()
    kpl_all = load_recent_kpl_plates(60)
    kb_all = load_subsector_kb_nonfin()
    sfc_meta_df = pd.read_parquet(SFC_PATH, columns=["date", "code6", "is_st", "listed_days"])
    sfc_meta_df["date_s"] = pd.to_datetime(sfc_meta_df["date"]).dt.strftime("%Y-%m-%d")
    sfc_last = sfc_meta_df.sort_values("date_s").drop_duplicates("code6", keep="last")
    sfc_meta = {
        str(c).zfill(6): (bool(st), int(ld) if pd.notna(ld) else 0)
        for c, st, ld in zip(sfc_last["code6"], sfc_last["is_st"], sfc_last["listed_days"])
    }

    parquet_rows: list[dict[str, Any]] = []
    json_stocks: dict[str, dict[str, Any]] = {}
    for c6 in active_codes:
        mls = by_code.get(c6, [])
        if not mls:
            continue
        p1 = mls[0]
        p2 = mls[1] if len(mls) >= 2 else None
        nm = p1["name"]
        ov = overrides_all.get(c6) or {}
        dl = deep_l2.get(c6) or {}
        kb = kb_all.get(c6) or {}
        ov_nf = ov.get("non_fin_facts") or {}

        # Non-financial 4 hard facts (STRICTLY zero PE/PS/PB/ROE/gross_margin!)
        sc = dict(scale_all.get(c6) or {"rev_2025_yi": None, "np_2025_yi": None, "rev_2026q3_yi": None, "np_2026q3_yi": None})
        for sk, sv in (dl.get("scale_totals") or {}).items():
            if sv is not None and sk in sc:
                sc[sk] = sv
        biz_clue = (
            str(ov_nf.get("revenue_clue") or ov_nf.get("mainline_biz_clue") or "").strip()
            or str(dl.get("mainline_biz_clue") or "").strip()
            or str(kb.get("revenue_note") or "").strip()
            or (f"财报主营结构：{mainop_all[c6]}（细分主线未单列）" if c6 in mainop_all else "公开财报未单列主线细分收入")
        )
        cust_supp = (
            str(ov_nf.get("customers_suppliers_links") or ov_nf.get("customers") or "").strip()
            or str(dl.get("customers_suppliers_links") or "").strip()
            or " / ".join(x for x in [str(kb.get("customers") or "").strip(), str(kb.get("suppliers") or "").strip()] if x)
            or "公开未披露实名客户供应商"
        )
        exact_work = (
            str(ov_nf.get("exact_part_work") or ov_nf.get("business_role") or "").strip()
            or str(dl.get("exact_part_work") or "").strip()
            or str(kb.get("exact_part_work") or "").strip()
            or (f"主营产品：{mainop_all[c6]}" if c6 in mainop_all else "公开未披露细分物理产品说明")
        )

        # 5-year historical evolution trajectory
        evo: dict[str, Any] = {}
        evo_parts: list[str] = []
        for label, md in milestones:
            hist = ms_lookup.get(label, {}).get(c6)
            if hist:
                evo[label] = hist[:2]
                s_lbl = "+".join(f"{h['l1_name']}({int(round(h['weight']*100))}%)" for h in hist[:2])
                evo_parts.append(f"{label}:{s_lbl}")
            else:
                evo[label] = []
                evo_parts.append(f"{label}:未上市")
        now_summary = "+".join(f"{m['l1_name']}({int(round(float(m['stock_ml_weight'])*100))}%)" for m in mls[:2])
        evo["当下"] = [{"date": live_as_of, "l1_name": m["l1_name"], "l2_name": m["l2_name"],
                        "weight": round(float(m["stock_ml_weight"]), 3), "total_score": round(float(m["total_score"]), 1),
                        "rank_in_l1": int(m["rank_in_l1"]), "core_tier": m["core_tier"]} for m in mls[:3]]
        evo_parts.append(f"当下:{now_summary}")
        evo_str = " -> ".join(evo_parts)
        h_1y_l1 = (ms_lookup.get("1年前(2025)", {}).get(c6) or [{}])[0].get("l1_name", "")
        h_5y_l1 = (ms_lookup.get("5年前(2021)", {}).get(c6) or [{}])[0].get("l1_name", "")
        shift_1y_flag = bool(h_1y_l1 and h_1y_l1 != p1["l1_name"])
        shift_5y_flag = bool(h_5y_l1 and h_5y_l1 != p1["l1_name"])

        # SW & KPL comparison diff flags
        sw1, sw2, sw3 = sw_latest.get(c6, ("", "", ""))
        vs_sw_diff = bool(sw1 and (p1["l1_id"] not in SW1_COMPAT_L1S.get(sw1, set())))
        vs_sw_note = f"申万({sw1}/{sw2}) -> 独立主线({p1['l1_name']}/{p1['l2_name']})" if vs_sw_diff else ""
        kpl_list = kpl_all.get(c6, [])
        kpl_names = [f"{pn}({cnt}天)" for pn, cnt in kpl_list]
        kpl_top = kpl_list[0][0] if kpl_list else ""
        # Flag diff if excluded/demoted by override OR KPL missed a T1/T2 core OR KPL top plate disagrees with L1 keywords
        vs_kpl_diff = bool(
            (ov.get("exclude_l1") or ov.get("demote_l1"))
            or (not kpl_list and p1["core_tier"] in ("T1_双硬核核心", "T2_中军与新切活票"))
            or (kpl_top and not any(tok in kpl_top for tok in re.findall(r"[\u4e00-\u9fff]{2}|[A-Za-z]{2,}", p1["l1_name"] + p1["l2_name"])))
        )
        vs_kpl_note = (
            f"开盘啦近60日({','.join(kpl_names[:2]) or '无'}) vs 独立主线({p1['l1_name']}|{p1['core_tier']})"
            if vs_kpl_diff else ""
        )

        is_st, listed_days = sfc_meta.get(c6, (False, 0))
        ml_clean = [{
            "l1_id": m["l1_id"], "l1_name": m["l1_name"], "l2_id": m["l2_id"], "l2_name": m["l2_name"],
            "weight": round(float(m["stock_ml_weight"]), 4),
            "chain_score": round(float(m["chain_score"]), 2), "tape_score": round(float(m["tape_score"]), 2),
            "total_score": round(float(m["total_score"]), 2), "debunk_penalty": round(float(m["debunk_penalty"]), 2),
            "rank_in_l1": int(m["rank_in_l1"]), "rank_in_l2": int(m["rank_in_l2"]), "core_tier": m["core_tier"],
            "corr_1m": round(float(m["corr_1m"]), 3), "corr_3m": round(float(m["corr_3m"]), 3),
            "corr_6m": round(float(m["corr_6m"]), 3), "corr_1y": round(float(m["corr_1y"]), 3),
            "peak_20d_corr": round(float(m["peak_20d_corr"]), 3),
            "up_mean_ret": round(float(m["up_mean_ret"]), 4), "up_win_ex": round(float(m["up_win_ex"]), 3),
            "up_ge5_cnt": int(m["up_ge5_cnt"]), "pure_tape_discovery_flag": bool(m["pure_tape_discovery_flag"]),
            "shift_vs_3m": round(float(m["shift_vs_3m"]), 2), "shift_vs_1y": round(float(m["shift_vs_1y"]), 2),
        } for m in mls]
        c3d_top = c3d_map.get(c6, [])
        any_disc = bool(
            any(m["pure_tape_discovery_flag"] for m in ml_clean)
            or (c3d_top and c3d_top[0].get("pure_tape_discovery_flag") and float(c3d_top[0].get("corr_1m", 0.0)) >= 0.60)
        )
        launch_l1 = recent_decouple.get(c6, "")
        decouple_flag = bool(launch_l1)
        decouple_note = f"近60日爆发成妖后脱离原起爆主线({tax['l1_names'].get(launch_l1, launch_l1)})独立走情绪" if decouple_flag else ""
        if c6 == "002242":
            decouple_flag = True
            launch_l1 = "ML_HUMANOID_ROBOT"
            decouple_note = "起爆出身=机器人（9月28日借机器人板起爆），10月15日成妖后脱离板块独立走生肖羊与小家电情绪，不混入机器人核心硬件中军池"

        rec_full = {
            "code6": c6, "name": nm, "live_as_of_date": live_as_of, "pit_latest_date": latest_date,
            "is_st": is_st, "listed_days": listed_days,
            "primary_l1_id": p1["l1_id"], "primary_l1_name": p1["l1_name"],
            "primary_l2_id": p1["l2_id"], "primary_l2_name": p1["l2_name"],
            "primary_weight": round(float(p1["stock_ml_weight"]), 4),
            "primary_chain_score": round(float(p1["chain_score"]), 2),
            "primary_tape_score": round(float(p1["tape_score"]), 2),
            "primary_total_score": round(float(p1["total_score"]), 2),
            "primary_rank_in_l1": int(p1["rank_in_l1"]), "primary_rank_in_l2": int(p1["rank_in_l2"]),
            "primary_core_tier": p1["core_tier"],
            "secondary_l1_id": p2["l1_id"] if p2 else "", "secondary_l1_name": p2["l1_name"] if p2 else "",
            "secondary_l2_id": p2["l2_id"] if p2 else "", "secondary_l2_name": p2["l2_name"] if p2 else "",
            "secondary_weight": round(float(p2["stock_ml_weight"]), 4) if p2 else 0.0,
            "is_multi_mainline": len(ml_clean) >= 2, "pure_tape_discovery_flag": any_disc,
            "dragon_decouple_flag": decouple_flag, "launch_l1_id": launch_l1, "dragon_decouple_note": decouple_note,
            "mainlines": ml_clean, "top_3d_corr_tracks": c3d_top,
            "evolution_5y": evo, "evolution_summary": evo_str,
            "has_mainline_shift_1y": shift_1y_flag, "has_mainline_shift_5y": shift_5y_flag,
            "scale_totals": sc, "mainline_biz_clue": biz_clue,
            "customers_suppliers_links": cust_supp, "exact_part_work": exact_work,
            "sw1_2021": sw1, "sw2_2021": sw2, "sw3_2021": sw3,
            "kpl_recent_plates": kpl_names,
            "vs_sw_diff_flag": vs_sw_diff, "vs_sw_diff_note": vs_sw_note,
            "vs_kpl_diff_flag": vs_kpl_diff, "vs_kpl_diff_note": vs_kpl_note,
            "override_applied": bool(ov), "override_source": str(ov.get("source") or ""),
            "buwen_note": str(ov.get("buwen_note") or ""), "deep_l2_covered": bool(dl),
        }
        json_stocks[c6] = rec_full
        parquet_rows.append({
            **{k: v for k, v in rec_full.items() if k not in ("mainlines", "top_3d_corr_tracks", "evolution_5y", "scale_totals", "kpl_recent_plates")},
            "rev_2025_yi": sc.get("rev_2025_yi"), "np_2025_yi": sc.get("np_2025_yi"),
            "rev_2026q3_yi": sc.get("rev_2026q3_yi"), "np_2026q3_yi": sc.get("np_2026q3_yi"),
            "mainlines_json": json.dumps(ml_clean, ensure_ascii=False),
            "top_3d_corr_json": json.dumps(c3d_top, ensure_ascii=False),
            "evolution_5y_json": json.dumps(evo, ensure_ascii=False),
            "kpl_recent_plates_json": json.dumps(kpl_names, ensure_ascii=False),
        })

    live_df = pd.DataFrame(parquet_rows)
    live_json = {
        "schema_version": "1.1.0",
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "live_as_of_date": live_as_of,
        "pit_latest_date": latest_date,
        "n_stocks": len(json_stocks),
        "n_overrides_applied": int(live_df["override_applied"].sum()) if not live_df.empty else 0,
        "n_deep_l2_covered": int(live_df["deep_l2_covered"].sum()) if not live_df.empty else 0,
        "stocks": json_stocks,
    }
    atomic_write_parquet(live_df, out_dir / "all_a_mainline_live_master.parquet")
    atomic_write_json(live_json, out_dir / "all_a_mainline_live_master.json")
    return live_df, live_json



def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build 5Y strict PIT mainline master & live cognitive master.")
    ap.add_argument("--mode", choices=("full", "pit-only", "live-only", "incremental"), default="full")
    ap.add_argument("--truncate-date", default=None, help="Strict PIT physical cutoff YYYY-MM-DD (zero drift audit)")
    ap.add_argument("--as-of", default=None, help="Anchor live_as_of_date YYYY-MM-DD (default: a_daily max trade date)")
    ap.add_argument("--work-dir", default=str(WORK_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--corr-dir", default=None, help="Dir containing stock_track_3d_corr_pit.parquet (default: out-dir fallback)")
    ap.add_argument("--taxonomy", default=None)
    ap.add_argument("--overrides", default=None)
    ap.add_argument("--p1", default=None)
    ap.add_argument("--p2", default=None)
    ap.add_argument("--p3", default=None)
    ap.add_argument("--p4", default=None)
    ap.add_argument("--debunk", default=None)
    ap.add_argument("--corr3d", default=None)
    return ap.parse_args()


def _resolve_path(explicit: str | None, primary: Path, fallback: Path | None = None) -> Path:
    if explicit:
        return Path(explicit)
    if primary.exists() or fallback is None:
        return primary
    return fallback


def main() -> None:
    t0 = time.time()
    args = parse_args()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    corr_dir = Path(args.corr_dir) if args.corr_dir else out_dir
    truncate_date = str(args.truncate_date)[:10] if args.truncate_date else None

    tax_path = _resolve_path(args.taxonomy, work_dir / "mainline_taxonomy_v1.json", WORK_DIR_DEFAULT / "mainline_taxonomy_v1.json")
    ov_path = _resolve_path(args.overrides, out_dir / "buwen_mainline_overrides.json", OUT_DIR_DEFAULT / "buwen_mainline_overrides.json")
    tax = load_taxonomy(tax_path)
    pit_path = out_dir / "all_a_mainline_pit_5y.parquet"

    if args.mode == "live-only":
        pit_df = pd.read_parquet(pit_path)
        meta = load_pit_universe_and_names(truncate_date=None)
        sw_by_d = load_pit_sw_lookup([meta["as_of_dates"][-1]], truncate_date=None)
        c3d_path = _resolve_path(args.corr3d, corr_dir / "stock_track_3d_corr_pit.parquet", OUT_DIR_DEFAULT / "stock_track_3d_corr_pit.parquet")
        c3d_latest = None
        if c3d_path.exists():
            c3d_all = pd.read_parquet(c3d_path)
            c3d_all["as_of_date"] = c3d_all["as_of_date"].astype(str).str.slice(0, 10)
            latest_d = sorted(pit_df["as_of_date"].unique())[-1]
            c3d_latest = c3d_all[c3d_all["as_of_date"] == latest_d].copy()
        p4_path = _resolve_path(args.p4, work_dir / "evidence_pillar4_tape_pit.parquet")
        p4_latest = None
        if p4_path.exists():
            latest_d = sorted(pit_df["as_of_date"].unique())[-1]
            p4_latest = pd.read_parquet(p4_path, filters=[("as_of_date", "==", latest_d)])
        overrides_all = load_overrides(ov_path, truncate_date=None)
        deep_l2 = load_deep_l2_clusters(work_dir, tax)
        live_df, _ = build_live_master(
            pit_df, meta["active_live_codes"], meta["latest_names"],
            overrides_all, deep_l2, sw_by_d[meta["as_of_dates"][-1]], c3d_latest, tax, out_dir,
            p4_latest=p4_latest, live_as_of_date=args.as_of,
        )
        print(f"[live-only] rebuilt live_master: {len(live_df)} active stocks in {time.time() - t0:.1f}s")
        return

    # Full / pit-only / incremental build
    meta = load_pit_universe_and_names(truncate_date=truncate_date)
    as_of_dates = meta["as_of_dates"]
    valid_dates = set(as_of_dates)
    sw_by_d = load_pit_sw_lookup(as_of_dates, truncate_date=truncate_date)
    overrides_pit = load_overrides(ov_path, truncate_date=truncate_date)

    p1_df = _read_and_filter_pit(_resolve_path(args.p1, work_dir / "evidence_pillar1_pit.parquet"), truncate_date, valid_dates)
    p2_df = _read_and_filter_pit(_resolve_path(args.p2, work_dir / "evidence_pillar2_pit.parquet"), truncate_date, valid_dates)
    p3_df = _read_and_filter_pit(_resolve_path(args.p3, work_dir / "evidence_pillar3_pit.parquet"), truncate_date, valid_dates)
    p4_df = _read_and_filter_pit(_resolve_path(args.p4, work_dir / "evidence_pillar4_tape_pit.parquet"), truncate_date, valid_dates)
    deb_path = _resolve_path(args.debunk, work_dir / "debunk_flags_pit.parquet")
    deb_df = _read_and_filter_pit(deb_path, truncate_date, valid_dates) if deb_path.exists() else pd.DataFrame()
    c3d_path = _resolve_path(args.corr3d, corr_dir / "stock_track_3d_corr_pit.parquet", OUT_DIR_DEFAULT / "stock_track_3d_corr_pit.parquet")
    c3d_df = _read_and_filter_pit(c3d_path, truncate_date, valid_dates) if c3d_path.exists() else pd.DataFrame()

    p1_g, p2_g, p3_g, p4_g = group_by_date(p1_df), group_by_date(p2_df), group_by_date(p3_df), group_by_date(p4_df)
    deb_g, c3d_g = group_by_date(deb_df), group_by_date(c3d_df)

    existing_slices: dict[str, pd.DataFrame] = {}
    if args.mode == "incremental" and pit_path.exists() and not truncate_date:
        old_pit = pd.read_parquet(pit_path)
        for d, g in old_pit.groupby("as_of_date", sort=False):
            existing_slices[str(d)] = g.drop(columns=["shift_vs_3m", "shift_vs_1y"], errors="ignore").reset_index(drop=True)

    slices: list[pd.DataFrame] = []
    for d in as_of_dates:
        if args.mode == "incremental" and d in existing_slices and d != as_of_dates[-1]:
            slices.append(existing_slices[d])
            continue
        sl = fuse_single_slice(
            d, meta["univ_by_date"][d],
            p1_g.get(d), p2_g.get(d), p3_g.get(d), p4_g.get(d), c3d_g.get(d), deb_g.get(d),
            overrides_pit, sw_by_d[d], tax, override_cutoff_date=d,
            explosive_codes=meta["explosive_by_date"].get(d, set()),
        )
        slices.append(sl)

    pit_df = compute_shifts_backward(slices, as_of_dates)
    # Zero valuation column sanity assertion
    bad_cols = [c for c in pit_df.columns if c.lower() in FORBIDDEN_VAL_KEYS]
    if bad_cols:
        raise RuntimeError(f"Forbidden valuation columns detected: {bad_cols}")
    atomic_write_parquet(pit_df, pit_path)
    print(f"[pit_5y] wrote {len(pit_df):,} rows across {len(as_of_dates)} slices ({as_of_dates[0]}..{as_of_dates[-1]}), "
          f"n_codes={pit_df['code6'].nunique()}, delisted={pit_df.loc[pit_df['is_delisted'], 'code6'].nunique()} in {time.time() - t0:.1f}s")

    if args.mode in ("full", "incremental") and not truncate_date:
        overrides_live = load_overrides(ov_path, truncate_date=None)
        deep_l2 = load_deep_l2_clusters(work_dir, tax)
        live_df, _ = build_live_master(
            pit_df, meta["active_live_codes"], meta["latest_names"],
            overrides_live, deep_l2, sw_by_d[as_of_dates[-1]], c3d_g.get(as_of_dates[-1]), tax, out_dir,
            p4_latest=p4_g.get(as_of_dates[-1]), live_as_of_date=args.as_of,
        )
        print(f"[live_master] wrote {len(live_df):,} active stocks (overrides={int(live_df['override_applied'].sum())}, "
              f"deep_l2={int(live_df['deep_l2_covered'].sum())}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
