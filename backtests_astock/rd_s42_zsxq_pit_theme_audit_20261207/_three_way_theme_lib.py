#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_three_way_theme_lib.py — Strict-PIT (<= T-1) 3-way theme engine: ZSXQ Family-Weighted vs KPL vs Shenwan."""
from __future__ import annotations

import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
EV_PQ = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207/zsxq_pit_theme_events.parquet"
KPL_JL = ROOT / "sim-portfolio/data/kpl_plates_2018_2026_merged.jsonl"
SW_PQ = ROOT / "sim-portfolio/data/v3_deps/sw_2021_pit_clean.parquet"

# Merge interchangeable/same-origin ZSXQ sub_ids into unified physical families
# (e.g. optical/CPO/NPO/fiber/high-speed interconnect = one concept family)
SUB_TO_FAM: dict[str, str] = {
    "SUB_OPTICAL_CPO": "FAM_OPTICAL_CONN",
    "SUB_FIBER_LASER_COMM": "FAM_OPTICAL_CONN",
    "SUB_HIGHSPEED_CONNECT_COPPER": "FAM_OPTICAL_CONN",
    "SUB_PCB_CCL": "FAM_PCB_CCL",
    "SUB_LIQUID_COOLING_DC_POWER": "FAM_DC_POWER_COOL",
    "SUB_AI_CHIP_COMPUTE": "FAM_AI_COMPUTE",
    "SUB_SEMI_EQUIP_MAT": "FAM_SEMI_CHAIN",
    "SUB_MEMORY_CHIP": "FAM_SEMI_CHAIN",
    "SUB_IC_DESIGN_SIC": "FAM_SEMI_CHAIN",
    "SUB_AI_AGENT_SAAS": "FAM_AI_APP",
    "SUB_GAMING_MEDIA": "FAM_AI_APP",
    "SUB_HUAWEI_ECO": "FAM_HUAWEI_ECO",
    "SUB_CYBERSEC_XINCHUANG": "FAM_XINCHUANG_DATA",
    "SUB_DATA_ELEMENT_DIGITAL": "FAM_XINCHUANG_DATA",
    "SUB_HUMANOID_ROBOT": "FAM_ROBOT",
    "SUB_CNC_AUTOMATION": "FAM_ROBOT",
    "SUB_CONSUMER_ELEC_APPLE": "FAM_CONSUMER_ELEC",
    "SUB_MLCC_PASSIVE": "FAM_CONSUMER_ELEC",
    "SUB_LITHIUM_BATTERY": "FAM_BATTERY",
    "SUB_SOLID_STATE_BATTERY": "FAM_BATTERY",
    "SUB_SOLAR_PV": "FAM_NEW_ENERGY",
    "SUB_WIND_POWER": "FAM_NEW_ENERGY",
    "SUB_ENERGY_STORAGE_GRID": "FAM_NEW_ENERGY",
    "SUB_NUCLEAR_FUSION": "FAM_NUCLEAR_HYDRO",
    "SUB_HYDROGEN_GREEN_FUEL": "FAM_NUCLEAR_HYDRO",
    "SUB_COMMERCIAL_SPACE": "FAM_AERO_SPACE",
    "SUB_LOW_ALTITUDE_EVTOL": "FAM_AERO_SPACE",
    "SUB_DEFENSE_AERO": "FAM_AERO_SPACE",
    "SUB_INNOVATIVE_PHARMA": "FAM_BIOPHARMA",
    "SUB_CXO_LIFE_SCI": "FAM_BIOPHARMA",
    "SUB_MEDTECH_SERVICE": "FAM_BIOPHARMA",
    "SUB_TCM_PHARMA_RETAIL": "FAM_TCM_PHARMA",
    "SUB_EV_OEM": "FAM_AUTO_SMART",
    "SUB_AUTO_PARTS": "FAM_AUTO_SMART",
    "SUB_AUTO_DRIVING": "FAM_AUTO_SMART",
    "SUB_RAREEARTH_MINOR_METAL": "FAM_METALS",
    "SUB_COPPER_ALUMINUM": "FAM_METALS",
    "SUB_GOLD_PRECIOUS": "FAM_METALS",
    "SUB_CHEMICAL_CYCLICAL": "FAM_CHEM_MAT",
    "SUB_SPECIALTY_MATERIALS": "FAM_CHEM_MAT",
    "SUB_OIL_GAS": "FAM_TRAD_ENERGY",
    "SUB_COAL_THERMAL": "FAM_TRAD_ENERGY",
    "SUB_FOOD_BEV_NEWCONSUME": "FAM_CONSUME",
    "SUB_BAIJIU": "FAM_CONSUME",
    "SUB_APPAREL_HOME_APPLIANCE": "FAM_CONSUME",
    "SUB_TRAVEL_AVIATION": "FAM_CONSUME",
    "SUB_BROKER_FINTECH": "FAM_FINANCE",
    "SUB_BANK_HIGH_DIVIDEND": "FAM_FINANCE",
    "SUB_INSURANCE": "FAM_FINANCE",
    "SUB_REAL_ESTATE": "FAM_INFRA_RE",
    "SUB_INFRA_CEMENT": "FAM_INFRA_RE",
    "SUB_SHIPPING_EXPORT": "FAM_LOGISTICS_EXP",
    "SUB_EXPRESS_LOGISTICS": "FAM_LOGISTICS_EXP",
    "SUB_RAIL_MACHINERY": "FAM_MACHINERY",
    "SUB_AGRI_HOG_SEED": "FAM_AGRI",
    "SUB_SOE_MA": "FAM_SOE_MA",
    "SUB_QUANTUM_BCI": "FAM_FRONTIER",
    "SUB_ENV_CARBON": "FAM_ENV",
    "SUB_SILVER_ECONOMY": "FAM_CONSUME",
    "SUB_EDUCATION": "FAM_CONSUME",
}

OVERSEAS_CORE_FAMS = {"FAM_OPTICAL_CONN", "FAM_PCB_CCL", "FAM_DC_POWER_COOL"}
NON_KPL_EXACT = {"其他", "公告", "ST板块", "ST摘帽", "摘帽", "次新股", "新股与次新股", "业绩增长", "业绩预增", "高送转", "股份回购", "回购", "增持"}
NON_KPL_SUBSTR = ("ST板块", "ST摘帽", "次新股", "业绩增长", "业绩预增", "季报增长", "半年报增长", "中报增长", "年报增长", "高送", "回购", "北交所")


def _valid_kpl(name: str) -> bool:
    s = name.strip()
    if not s or s in NON_KPL_EXACT:
        return False
    return not any(k in s for k in NON_KPL_SUBSTR)


def _split_kpl_plate(raw: str) -> list[str]:
    out = []
    for part in str(raw).split(","):
        p = part.split("(")[0].strip()
        if _valid_kpl(p) and p not in out:
            out.append(p)
    return out


class ThreeWayThemeEngine:
    """Strict-PIT (<= T-1) ZSXQ family-weighted, KPL daily/rolling, and Shenwan SW2 engine."""

    def __init__(self):
        # 1) ZSXQ events indexed by (c6, fam) -> (sorted dates, cum_cnts)
        ev = pd.read_parquet(EV_PQ)
        ev["code6"] = ev["code6"].astype(str).str.zfill(6)
        ev["dt"] = ev["activation_date"].astype(str).str[:10]
        ev["fam"] = ev["sub_id"].map(SUB_TO_FAM).fillna(ev["sub_id"])
        # For each (code6, sub_id), cum_cnt is monotonic; sum across sub_ids in same fam via event deltas
        ev = ev.sort_values(["code6", "sub_id", "dt"])
        ev["prev_cnt"] = ev.groupby(["code6", "sub_id"])["cum_cnt"].shift(1).fillna(0).astype(int)
        ev["delta"] = (ev["cum_cnt"].astype(int) - ev["prev_cnt"]).clip(lower=0)
        fam_daily = ev.groupby(["code6", "fam", "dt"], as_index=False)["delta"].sum()
        fam_daily = fam_daily.sort_values(["code6", "fam", "dt"])
        fam_daily["fam_cum"] = fam_daily.groupby(["code6", "fam"])["delta"].cumsum()

        self.zsxq_by_c6: dict[str, dict[str, tuple[list[str], list[int]]]] = defaultdict(dict)
        for (c6, fam), g in fam_daily.groupby(["code6", "fam"], sort=False):
            self.zsxq_by_c6[c6][fam] = (g["dt"].tolist(), g["fam_cum"].astype(int).tolist())

        # 2) Shenwan PIT intervals
        sw = pd.read_parquet(SW_PQ)
        sw = sw[sw["sw2"].notna()].copy()
        sw["code6"] = sw["code"].astype(str).str.zfill(6)
        sw["s_dt"] = sw["start_date"].astype(str).str[:10]
        sw["e_dt"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
        self.sw_by_c6: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        for r in sw.itertuples():
            self.sw_by_c6[r.code6].append((r.s_dt, r.e_dt, str(r.sw1), str(r.sw2)))

        # 3) KPL daily limit-up plates (2024-06-01 .. 2026-12-04 so 60d lookback is warm on 2025-02-14)
        self.kpl_dates: list[str] = []
        self.kpl_day_zt_stocks: dict[str, set[str]] = {}
        self.kpl_day_plate_cnt: dict[str, dict[str, int]] = {}
        self.kpl_day_stock_plates: dict[str, dict[str, list[str]]] = {}
        with open(KPL_JL, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                dt = str(d.get("date", ""))[:10]
                if dt < "2024-06-01":
                    continue
                p_cnt: dict[str, int] = defaultdict(int)
                stk_p: dict[str, list[str]] = defaultdict(list)
                zt_set: set[str] = set()
                for item in d.get("plates", []):
                    toks = _split_kpl_plate(item.get("plate", ""))
                    stks = [str(s[0]).strip()[:6].zfill(6) for s in item.get("stocks", []) if s]
                    for c6 in stks:
                        zt_set.add(c6)
                    if not toks:
                        continue
                    for c6 in stks:
                        for tk in toks:
                            if tk not in stk_p[c6]:
                                stk_p[c6].append(tk)
                    for tk in toks:
                        p_cnt[tk] += len(stks)
                self.kpl_dates.append(dt)
                self.kpl_day_zt_stocks[dt] = zt_set
                self.kpl_day_plate_cnt[dt] = dict(p_cnt)
                self.kpl_day_stock_plates[dt] = dict(stk_p)
        self.kpl_dates.sort()
        self._day_cache: dict[str, dict] = {}


    def _zsxq_fam_cnts(self, c6: str, asof_dt: str) -> dict[str, int]:
        fmap = self.zsxq_by_c6.get(c6)
        if not fmap:
            return {}
        out: dict[str, int] = {}
        for fam, (dts, cnts) in fmap.items():
            idx = bisect.bisect_right(dts, asof_dt) - 1
            if idx >= 0 and cnts[idx] > 0:
                out[fam] = cnts[idx]
        return out

    def _sw_asof(self, c6: str, asof_dt: str) -> tuple[str, str]:
        for s_dt, e_dt, sw1, sw2 in self.sw_by_c6.get(c6, ()):
            if s_dt <= asof_dt <= e_dt:
                return sw1, sw2
        return "", ""

    def _get_day_ctx(self, dt: str) -> dict:
        if dt in self._day_cache:
            return self._day_cache[dt]
        pos = bisect.bisect_left(self.kpl_dates, dt) - 1
        if pos < 0:
            ctx = {"prev_dt": "", "prev30_dt": "", "z_heat": {}, "z_top3": set(), "kpl_cnt": {}, "kpl_top3": set(), "sw2_cnt": {}, "sw2_top3": set(), "kpl60_stk": {}}
            self._day_cache[dt] = ctx
            return ctx
        prev_dt = self.kpl_dates[pos]
        prev20_dt = self.kpl_dates[max(0, pos - 20)]
        zt_stks = self.kpl_day_zt_stocks.get(prev_dt, set())

        # Market ZSXQ family heat on T-1 (weighted by each T-1 limit-up stock's PIT family share!)
        z_heat: dict[str, float] = defaultdict(float)
        sw2_cnt: dict[str, int] = defaultdict(int)
        for c6 in zt_stks:
            fc = self._zsxq_fam_cnts(c6, prev_dt)
            tot = sum(fc.values())
            if tot > 0:
                for f, v in fc.items():
                    z_heat[f] += v / tot
            _, sw2 = self._sw_asof(c6, prev_dt)
            if sw2:
                sw2_cnt[sw2] += 1
        z_top3 = {k for k, _ in sorted(z_heat.items(), key=lambda x: -x[1])[:3] if z_heat[k] >= 1.0}
        sw2_top3 = {k for k, _ in sorted(sw2_cnt.items(), key=lambda x: -x[1])[:3] if sw2_cnt[k] >= 2}
        kpl_cnt = self.kpl_day_plate_cnt.get(prev_dt, {})
        kpl_top3 = {k for k, _ in sorted(kpl_cnt.items(), key=lambda x: -x[1])[:3] if kpl_cnt[k] >= 2}

        # Rolling 60-day KPL stock->plate counts (strictly <= prev_dt)
        kpl60_stk: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for j in range(max(0, pos - 59), pos + 1):
            for c6, pls in self.kpl_day_stock_plates.get(self.kpl_dates[j], {}).items():
                for p in pls:
                    kpl60_stk[c6][p] += 1
        ctx = {
            "prev_dt": prev_dt, "prev20_dt": prev20_dt,
            "z_heat": dict(z_heat), "z_top3": z_top3,
            "kpl_cnt": kpl_cnt, "kpl_top3": kpl_top3,
            "sw2_cnt": dict(sw2_cnt), "sw2_top3": sw2_top3,
            "kpl60_stk": kpl60_stk,
        }
        self._day_cache[dt] = ctx
        return ctx

    def attach(self, df: pd.DataFrame, dt_col: str, c6_col: str) -> pd.DataFrame:
        out = df.copy()
        dts = out[dt_col].astype(str).str[:10].tolist()
        c6s = out[c6_col].astype(str).str.zfill(6).tolist()
        rows = []
        for dt, c6 in zip(dts, c6s):
            ctx = self._get_day_ctx(dt)
            pdt, p20 = ctx["prev_dt"], ctx["prev20_dt"]
            fc = self._zsxq_fam_cnts(c6, pdt) if pdt else {}
            tot = sum(fc.values())
            if tot > 0:
                ranked = sorted(fc.items(), key=lambda x: -x[1])
                w_map = {f: v / tot for f, v in ranked}
                top1_f, w1 = ranked[0][0], w_map[ranked[0][0]]
                w2 = w_map[ranked[1][0]] if len(ranked) >= 2 else 0.0
                w3 = w_map[ranked[2][0]] if len(ranked) >= 3 else 0.0
                hhi = sum(w * w for w in w_map.values())
                w_ov = sum(w_map.get(f, 0.0) for f in OVERSEAS_CORE_FAMS)
                z_w_hot = sum(w * ctx["z_heat"].get(f, 0.0) for f, w in w_map.items())
                top1_hot = top1_f in ctx["z_top3"]
                side_hot = any(f in ctx["z_top3"] for f, _ in ranked[1:])
                # Short-term 20d burst family
                fc20 = self._zsxq_fam_cnts(c6, p20) if p20 else {}
                d20 = {f: fc[f] - fc20.get(f, 0) for f in fc if fc[f] - fc20.get(f, 0) > 0}
                burst_f = max(d20.items(), key=lambda x: x[1])[0] if d20 else ""
                burst_hot = burst_f in ctx["z_top3"]
                active_f = max(w_map.keys(), key=lambda f: w_map[f] * ctx["z_heat"].get(f, 0.0))
                active_diff = (ctx["z_heat"].get(active_f, 0.0) > 0) and (active_f != top1_f)
                if top1_hot:
                    role = "A_MainResonance"
                elif side_hot or burst_hot:
                    role = "C_SideConceptHype"
                elif w1 >= 0.55:
                    role = "B_PureCoreNonHot"
                else:
                    role = "D_Scattered"
            else:
                top1_f, w1, w2, w3, hhi, w_ov, z_w_hot = "", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                top1_hot = side_hot = burst_hot = active_diff = False
                role = "E_ZeroZSXQ"

            # KPL yesterday + 60d rolling weighted heat
            y_pls = self.kpl_day_stock_plates.get(pdt, {}).get(c6, []) if pdt else []
            kpl_yest_top3 = any(p in ctx["kpl_top3"] for p in y_pls)
            kpl_yest_maxcnt = max((ctx["kpl_cnt"].get(p, 0) for p in y_pls), default=0)
            hist_p = ctx["kpl60_stk"].get(c6, {})
            htot = sum(hist_p.values())
            kpl_w_hot = sum((v / htot) * ctx["kpl_cnt"].get(p, 0) for p, v in hist_p.items()) if htot > 0 else 0.0
            kpl_60d_top1_hot = (max(hist_p.items(), key=lambda x: x[1])[0] in ctx["kpl_top3"]) if htot > 0 else False

            # SW2 yesterday heat
            _, sw2 = self._sw_asof(c6, pdt) if pdt else ("", "")
            sw2_hot_cnt = ctx["sw2_cnt"].get(sw2, 0) if sw2 else 0
            sw2_top3 = sw2 in ctx["sw2_top3"]
            rows.append((
                top1_f, tot, len(fc), w1, w2, w3, hhi, w_ov, z_w_hot,
                top1_hot, side_hot, burst_hot, active_diff, role,
                kpl_yest_top3, kpl_yest_maxcnt, kpl_w_hot, kpl_60d_top1_hot,
                sw2_hot_cnt, sw2_top3,
            ))
        cols = [
            "z_top1_fam", "z_tot_cnt", "z_nfam", "z_w1", "z_w2", "z_w3", "z_hhi", "z_w_ov", "z_w_hot",
            "z_top1_hot", "z_side_hot", "z_burst_hot", "z_active_diff", "z_role",
            "kpl_yest_top3", "kpl_yest_maxcnt", "kpl_w_hot", "kpl_60d_top1_hot",
            "sw2_hot_cnt", "sw2_top3",
        ]
        feat_df = pd.DataFrame(rows, columns=cols, index=out.index)
        return pd.concat([out, feat_df], axis=1)
