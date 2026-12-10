#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""zsxq_pit_theme_overlay.py — Reusable strictly-PIT (<= sig_date) ZSXQ weighted-concept overlay for S4.2 20cm.

Live-approved V3.0 upgrades (2026-12-07):
  1. 独立 20cm (dual_core_temp_radar.py): V3 gate — require A_MainResonance OR z_w_hot >= 2.0 (50/50 pert, H1/H2 dual-pass).
  2. 20cm 早盘真公募 (fast_20cm_ranglu_today.py): >=70 pure tiebreak — +4.0 sort boost when z_w1 >= 0.55 (never lowers 70 gate; 50/50 pert).
Zero yfinance (D12). Fail-safe degradation if ZSXQ parquet is unavailable.
"""
from __future__ import annotations

import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden!"
sys.dont_write_bytecode = True

SIM_DIR = Path(__file__).resolve().parent.parent
EV_CANDIDATES = (
    SIM_DIR / "data" / "zsxq_pit_theme_events.parquet",
    SIM_DIR / "backtests_astock2" / "l47_zsxq_theme_upgrade_20261207" / "zsxq_pit_theme_events.parquet",
)
KPL_MERGED = SIM_DIR / "data" / "kpl_plates_2018_2026_merged.jsonl"
KPL_V2 = SIM_DIR.parent / "news-dashboard" / "output" / "kpl_plates_v2.jsonl"

SUB_TO_FAM: dict[str, str] = {
    "SUB_OPTICAL_CPO": "FAM_OPTICAL_CONN", "SUB_FIBER_LASER_COMM": "FAM_OPTICAL_CONN", "SUB_HIGHSPEED_CONNECT_COPPER": "FAM_OPTICAL_CONN",
    "SUB_PCB_CCL": "FAM_PCB_CCL", "SUB_LIQUID_COOLING_DC_POWER": "FAM_DC_POWER_COOL", "SUB_AI_CHIP_COMPUTE": "FAM_AI_COMPUTE",
    "SUB_SEMI_EQUIP_MAT": "FAM_SEMI_CHAIN", "SUB_MEMORY_CHIP": "FAM_SEMI_CHAIN", "SUB_IC_DESIGN_SIC": "FAM_SEMI_CHAIN",
    "SUB_AI_AGENT_SAAS": "FAM_AI_APP", "SUB_GAMING_MEDIA": "FAM_AI_APP", "SUB_HUAWEI_ECO": "FAM_HUAWEI_ECO",
    "SUB_CYBERSEC_XINCHUANG": "FAM_XINCHUANG_DATA", "SUB_DATA_ELEMENT_DIGITAL": "FAM_XINCHUANG_DATA",
    "SUB_HUMANOID_ROBOT": "FAM_ROBOT", "SUB_CNC_AUTOMATION": "FAM_ROBOT",
    "SUB_CONSUMER_ELEC_APPLE": "FAM_CONSUMER_ELEC", "SUB_MLCC_PASSIVE": "FAM_CONSUMER_ELEC",
    "SUB_LITHIUM_BATTERY": "FAM_BATTERY", "SUB_SOLID_STATE_BATTERY": "FAM_BATTERY",
    "SUB_SOLAR_PV": "FAM_NEW_ENERGY", "SUB_WIND_POWER": "FAM_NEW_ENERGY", "SUB_ENERGY_STORAGE_GRID": "FAM_NEW_ENERGY",
    "SUB_NUCLEAR_FUSION": "FAM_NUCLEAR_HYDRO", "SUB_HYDROGEN_GREEN_FUEL": "FAM_NUCLEAR_HYDRO",
    "SUB_COMMERCIAL_SPACE": "FAM_AERO_SPACE", "SUB_LOW_ALTITUDE_EVTOL": "FAM_AERO_SPACE", "SUB_DEFENSE_AERO": "FAM_AERO_SPACE",
    "SUB_INNOVATIVE_PHARMA": "FAM_BIOPHARMA", "SUB_CXO_LIFE_SCI": "FAM_BIOPHARMA", "SUB_MEDTECH_SERVICE": "FAM_BIOPHARMA",
    "SUB_TCM_PHARMA_RETAIL": "FAM_TCM_PHARMA",
    "SUB_EV_OEM": "FAM_AUTO_SMART", "SUB_AUTO_PARTS": "FAM_AUTO_SMART", "SUB_AUTO_DRIVING": "FAM_AUTO_SMART",
    "SUB_RAREEARTH_MINOR_METAL": "FAM_METALS", "SUB_COPPER_ALUMINUM": "FAM_METALS", "SUB_GOLD_PRECIOUS": "FAM_METALS",
    "SUB_CHEMICAL_CYCLICAL": "FAM_CHEM_MAT", "SUB_SPECIALTY_MATERIALS": "FAM_CHEM_MAT",
    "SUB_OIL_GAS": "FAM_TRAD_ENERGY", "SUB_COAL_THERMAL": "FAM_TRAD_ENERGY",
    "SUB_FOOD_BEV_NEWCONSUME": "FAM_CONSUME", "SUB_BAIJIU": "FAM_CONSUME", "SUB_APPAREL_HOME_APPLIANCE": "FAM_CONSUME",
    "SUB_TRAVEL_AVIATION": "FAM_CONSUME", "SUB_SILVER_ECONOMY": "FAM_CONSUME", "SUB_EDUCATION": "FAM_CONSUME",
    "SUB_BROKER_FINTECH": "FAM_FINANCE", "SUB_BANK_HIGH_DIVIDEND": "FAM_FINANCE", "SUB_INSURANCE": "FAM_FINANCE",
    "SUB_REAL_ESTATE": "FAM_INFRA_RE", "SUB_INFRA_CEMENT": "FAM_INFRA_RE",
    "SUB_SHIPPING_EXPORT": "FAM_LOGISTICS_EXP", "SUB_EXPRESS_LOGISTICS": "FAM_LOGISTICS_EXP",
    "SUB_RAIL_MACHINERY": "FAM_MACHINERY", "SUB_AGRI_HOG_SEED": "FAM_AGRI",
    "SUB_SOE_MA": "FAM_SOE_MA", "SUB_QUANTUM_BCI": "FAM_FRONTIER", "SUB_ENV_CARBON": "FAM_ENV",
}

FAM_CN: dict[str, str] = {
    "FAM_OPTICAL_CONN": "光通信", "FAM_PCB_CCL": "PCB", "FAM_DC_POWER_COOL": "液冷电源",
    "FAM_AI_COMPUTE": "算力", "FAM_SEMI_CHAIN": "半导体", "FAM_AI_APP": "AI应用",
    "FAM_HUAWEI_ECO": "华为", "FAM_XINCHUANG_DATA": "信创数据", "FAM_ROBOT": "机器人",
    "FAM_CONSUMER_ELEC": "消费电子", "FAM_BATTERY": "锂电固态", "FAM_NEW_ENERGY": "光储风",
    "FAM_NUCLEAR_HYDRO": "核电氢能", "FAM_AERO_SPACE": "航天军工", "FAM_BIOPHARMA": "创新药",
    "FAM_TCM_PHARMA": "中药", "FAM_AUTO_SMART": "智驾汽车", "FAM_METALS": "有色金属",
    "FAM_CHEM_MAT": "化工材料", "FAM_TRAD_ENERGY": "油气煤炭", "FAM_CONSUME": "消费",
    "FAM_FINANCE": "金融", "FAM_INFRA_RE": "基建地产", "FAM_LOGISTICS_EXP": "航运物流",
    "FAM_MACHINERY": "机械", "FAM_AGRI": "农业", "FAM_SOE_MA": "并购重组",
    "FAM_FRONTIER": "量子脑机", "FAM_ENV": "环保",
}


_ENGINE_SINGLETON: dict[str, Any] = {}


def _load_engine() -> dict[str, Any] | None:
    if "loaded" in _ENGINE_SINGLETON:
        return _ENGINE_SINGLETON["loaded"]
    ev_path = next((p for p in EV_CANDIDATES if p.exists()), None)
    if ev_path is None or (not KPL_MERGED.exists() and not KPL_V2.exists()):
        _ENGINE_SINGLETON["loaded"] = None
        return None
    try:
        ev = pd.read_parquet(ev_path, columns=["code6", "sub_id", "activation_date", "cum_cnt"])
        ev["code6"] = ev["code6"].astype(str).str[:6].str.zfill(6)
        ev["dt"] = ev["activation_date"].astype(str).str[:10]
        ev["fam"] = ev["sub_id"].map(SUB_TO_FAM).fillna(ev["sub_id"])
        ev = ev.sort_values(["code6", "sub_id", "dt"])
        prev_c = ev.groupby(["code6", "sub_id"])["cum_cnt"].shift(1).fillna(0).astype(int)
        ev["delta"] = (ev["cum_cnt"].astype(int) - prev_c).clip(lower=0)
        fd = ev.groupby(["code6", "fam", "dt"], as_index=False)["delta"].sum().sort_values(["code6", "fam", "dt"])
        fd["fam_cum"] = fd.groupby(["code6", "fam"])["delta"].cumsum()
        by_c6: dict[str, dict[str, tuple[list[str], list[int]]]] = defaultdict(dict)
        for (c6, fam), g in fd.groupby(["code6", "fam"], sort=False):
            by_c6[c6][fam] = (g["dt"].tolist(), g["fam_cum"].astype(int).tolist())

        kpl_zt: dict[str, set[str]] = {}
        for kpl_fp in (KPL_MERGED, KPL_V2):
            if not kpl_fp.exists():
                continue
            with open(kpl_fp, encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    dt = str(obj.get("date", ""))[:10]
                    if dt < "2024-12-01":
                        continue
                    s = {
                        str(x[0] if isinstance(x, (list, tuple)) else x).strip()[:6].zfill(6)
                        for p in obj.get("plates", [])
                        for x in (p.get("stocks") or [])
                        if x
                    }
                    if s:
                        kpl_zt.setdefault(dt, set()).update(s)
        kpl_dts = sorted(kpl_zt.keys())
        eng = {"by_c6": by_c6, "kpl_dts": kpl_dts, "kpl_zt": kpl_zt, "day_cache": {}, "ev_max_dt": str(ev["dt"].max())}
        _ENGINE_SINGLETON["loaded"] = eng
        return eng
    except Exception as exc:
        sys.stderr.write(f"[WARN zsxq_pit_theme_overlay] _load_engine failed: {type(exc).__name__}: {exc}\n")
        _ENGINE_SINGLETON["loaded"] = None
        return None


def _fam_cnts(eng: dict[str, Any], c6: str, asof_dt: str) -> dict[str, int]:
    fmap = eng["by_c6"].get(c6)
    if not fmap:
        return {}
    out: dict[str, int] = {}
    for fam, (dts, cnts) in fmap.items():
        idx = bisect.bisect_right(dts, asof_dt) - 1
        if idx >= 0 and cnts[idx] > 0:
            out[fam] = cnts[idx]
    return out


def _day_heat(eng: dict[str, Any], sig_date: str) -> tuple[dict[str, float], set[str], str]:
    dc = eng["day_cache"]
    if sig_date in dc:
        return dc[sig_date]
    kpl_dts = eng["kpl_dts"]
    pos = bisect.bisect_right(kpl_dts, sig_date) - 1
    if pos < 0:
        res = ({}, set(), "")
        dc[sig_date] = res
        return res
    eff_dt = kpl_dts[pos]
    p20_dt = kpl_dts[max(0, pos - 20)]
    z_heat: dict[str, float] = defaultdict(float)
    for c6 in eng["kpl_zt"].get(eff_dt, ()):
        fc = _fam_cnts(eng, c6, eff_dt)
        tot = sum(fc.values())
        if tot > 0:
            for f, v in fc.items():
                z_heat[f] += v / tot
    z_top3 = {k for k, _ in sorted(z_heat.items(), key=lambda x: -x[1])[:3] if z_heat[k] >= 1.0}
    res = (dict(z_heat), z_top3, p20_dt)
    dc[sig_date] = res
    return res


def evaluate_zsxq_pit_overlay_pairs(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Evaluate strict-PIT (<= sig_date) ZSXQ overlay for a batch of (sig_date, code6) pairs."""
    eng = _load_engine()
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if eng is None:
        for sd, c6 in pairs:
            c6_z = str(c6).strip()[:6].zfill(6)
            out[(sd, c6_z)] = {
                "zsxq_overlay_ok": False, "z_role": "NA", "z_top1_fam": "", "z_w1": 0.0,
                "z_w_hot": 0.0, "z_tot_cnt": 0, "duli20_v3_pass": True, "l2_tiebreak_hit": False,
            }
        return out

    for sd, c6 in pairs:
        c6_z = str(c6).strip()[:6].zfill(6)
        z_heat, z_top3, p20_dt = _day_heat(eng, sd)
        fc = _fam_cnts(eng, c6_z, sd)
        tot = sum(fc.values())
        if tot > 0:
            ranked = sorted(fc.items(), key=lambda x: -x[1])
            w_map = {f: v / tot for f, v in ranked}
            top1_f, w1 = ranked[0][0], w_map[ranked[0][0]]
            z_w_hot = sum(w * z_heat.get(f, 0.0) for f, w in w_map.items())
            top1_hot = top1_f in z_top3
            side_hot = any(f in z_top3 for f, _ in ranked[1:])
            fc20 = _fam_cnts(eng, c6_z, p20_dt) if p20_dt else {}
            d20 = {f: fc[f] - fc20.get(f, 0) for f in fc if fc[f] - fc20.get(f, 0) > 0}
            burst_f = max(d20.items(), key=lambda x: x[1])[0] if d20 else ""
            if top1_hot:
                role = "A_MainResonance"
            elif side_hot or (burst_f in z_top3):
                role = "C_SideConceptHype"
            elif w1 >= 0.55:
                role = "B_PureCoreNonHot"
            else:
                role = "D_Scattered"
            fam_cn = FAM_CN.get(top1_f, top1_f)
        else:
            role, fam_cn, w1, z_w_hot = "E_ZeroZSXQ", "", 0.0, 0.0
        out[(sd, c6_z)] = {
            "zsxq_overlay_ok": True,
            "z_role": role,
            "z_top1_fam": fam_cn,
            "z_w1": round(float(w1), 4),
            "z_w_hot": round(float(z_w_hot), 3),
            "z_tot_cnt": int(tot),
            "duli20_v3_pass": bool((role == "A_MainResonance") or (z_w_hot >= 2.0)),
            "l2_tiebreak_hit": bool(w1 >= 0.55),
        }
    return out


def evaluate_zsxq_pit_overlay(sig_date: str, codes: list[str]) -> dict[str, dict[str, Any]]:
    """Single-date convenience wrapper returning {code6: overlay_dict}."""
    res = evaluate_zsxq_pit_overlay_pairs([(sig_date, c) for c in codes])
    return {str(c).strip()[:6].zfill(6): res[(sig_date, str(c).strip()[:6].zfill(6))] for c in codes}
