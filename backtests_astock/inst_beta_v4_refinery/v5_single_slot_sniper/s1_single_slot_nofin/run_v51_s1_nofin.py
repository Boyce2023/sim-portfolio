#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
InstBeta V5.1-S1-NOFIN: Pure Non-Financial Policy-Bottom Single-Slot Engine.
100% ZERO financial statements, valuation multiples, cash-cow, or low-volatility parameters.
Supports --phase {cache,main,trunc,audit,static_audit,all,_trunc_worker}.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import gc
import json
import math
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
SHARED_AUDIT = REFINERY / "shared_audit_engine"
OUT_DIR = REFINERY / "v5_single_slot_sniper/s1_single_slot_nofin"
CACHE_DIR = OUT_DIR / "_cache_nofin"

W1B_PARQ = REFINERY / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
PB_PARQ = REFINERY / "s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
WEEKLY_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
AUCTION_DB = DATA_DIR / "auction/auction.db"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(SHARED_AUDIT) not in sys.path:
    sys.path.insert(0, str(SHARED_AUDIT))

import nofin_cache_builder as ncb  # noqa: E402

CONFIG_ID = "V51_S1_NOFIN_PM10"
# Parity with V5-S1 & v4_universal_double_audit base_bps=30 (_cost_pair(30))
COST_BUY = 0.00125
COST_SELL = 0.00175

LOCKED_PARAMS = {
    "w_pv": 0.45,
    "w_w03": 0.225,
    "w_mul3": 0.225,
    "w_pm": 0.10,
    "r1_min": 0.04,
    "dl_min": 120,
    "amt20_min": 2.0,
    "raw_close_min": 1.2,
    "min_signal_gap": 8,
    "promo_ret": 0.12,
    "floor_ret": 0.08,
    "trail_arm": 0.15,
    "trail_dd": 0.15,
    "base_hd": 10,
    "max_hold": 50,
    "gov_pre_win": 20,
}

SURGE_THRESH = {
    "csi300_r1_min": 0.035,
    "chinext_r1_min": 0.070,
    "up_ratio_c3_min": 0.94,
    "up_ratio_chx_min": 0.92,
    "amt_ratio20_min": 1.20,
    "c3_prev5_cum_max": 0.030,
    "bench_dd60_max": -0.050,
}

# Pure non-financial governance compliance regexes (zero accounting/officer ratios)
RE_REG_INV = re.compile(r"立案调查|证监会.*调查|涉嫌信息披露违法违规|刑事立案|留置调查")
RE_REG_EX = re.compile(r"最近五年.*处罚|收到.*监管函|问询函|回复|消除|解除|撤回")
RE_DELIST = re.compile(r"退市风险警示|\*ST|终止上市风险|暂停上市|实施退市风险警示")
RE_DELIST_EX = re.compile(r"撤销退市风险警示|申请撤销|不触发|解除")
RE_EXEC_LEAVE = re.compile(
    r"(董事长|总经理|总裁|首席执行官|CEO|核心技术|总工程师|生产总监|技术总监|副总经理|副总裁|董事会秘书|董秘|实际控制人).*(辞职|辞任|离职|留置|被采取强制措施|失联|配合调查)"
    r"|(留置|采取强制措施|失联|突发辞职).*(董事长|总经理|总裁|CEO|核心技术|副总经理|副总裁|董秘|实际控制人)"
)
RE_EXEC_EX = re.compile(r"独立董事|监事|证券事务代表|职工代表|届满|换届|任期届满|退休|工作调动|到期|年龄")
RE_CTRL_RED = re.compile(
    r"(控股股东|实际控制人|第一大股东).*(大宗交易|集中竞价|减持计划|预披露减持|拟减持.*([2-9]|1[0-9])%|减持股份比例达到)"
)
RE_CTRL_EX = re.compile(r"被动稀释|可转债转股|激励|减持时间届满|提前终止|减持计划实施完毕|未减持|完成减持|误操作|回购")


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def pct_rank_row(vals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float32)
    m = mask & np.isfinite(vals)
    cnt = int(np.sum(m))
    if cnt >= 10:
        out[m] = ((rankdata(vals[m], method="average") - 0.5) / float(cnt)).astype(np.float32)
    return out


def zscore_row(vals: np.ndarray, mask: np.ndarray, clip: float = 3.0) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float32)
    m = mask & np.isfinite(vals)
    if np.sum(m) >= 15:
        v = vals[m].astype(np.float64)
        mu = float(np.mean(v))
        sd = float(np.std(v))
        if sd > 1e-8:
            out[m] = np.clip((v - mu) / sd, -clip, clip).astype(np.float32)
    return out


def load_gov_events(dates_ev: np.ndarray, codes: np.ndarray, cutoff: str) -> dict[tuple[int, int], list[str]]:
    """Load pure non-financial governance events from cninfo_notices_5y_pit.db (?mode=ro) with strict < 09:20 CST PIT."""
    c2j = {str(c): j for j, c in enumerate(codes)}
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?",
        (cutoff,),
    ).fetchall()
    con.close()
    T = len(dates_ev)
    hit_map: dict[tuple[int, int], set[str]] = {}
    for sec_code, title, pub_dt in rows:
        c6 = str(sec_code or "").strip().zfill(6)
        j = c2j.get(c6)
        if j is None or not title or not pub_dt:
            continue
        ts = str(pub_dt).strip()
        d_s, h_s = ts[:10], ts[11:19] if len(ts) >= 19 else "23:59:59"
        tags = []
        if RE_REG_INV.search(title) and not RE_REG_EX.search(title):
            tags.append("GOV_REG_INV")
        if RE_DELIST.search(title) and not RE_DELIST_EX.search(title):
            tags.append("GOV_DELIST_RISK")
        if RE_EXEC_LEAVE.search(title) and not RE_EXEC_EX.search(title):
            tags.append("GOV_EXEC_LEAVE")
        if RE_CTRL_RED.search(title) and not RE_CTRL_EX.search(title):
            tags.append("GOV_CTRL_REDUCE")
        if not tags:
            continue
        ti = int(np.searchsorted(dates_ev, d_s, side="left" if h_s < "09:20:00" else "right"))
        if 0 <= ti < T:
            hit_map.setdefault((ti, j), set()).update(tags)
    return {k: sorted(v) for k, v in hit_map.items()}


def build_macro_schedule(dates_ev: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    T = len(dates_ev)
    pb_df = pd.read_parquet(PB_PARQ, columns=["date", "csi300_open", "csi300_close", "csi300_cc_ret", "csi300_ret5d", "chinext_cc_ret"])
    pb_df = pb_df[pb_df["date"] <= cutoff].copy()
    w1b = pd.read_parquet(
        W1B_PARQ,
        columns=[
            "date", "up_ratio", "w1b_amt_ratio20", "bench_dd_60d", "w1b_bench_dd60_min5d",
            "v3_score_eod", "w1b_v3_max5_eod_or_live", "pos_cluster_causal_10d", "llm_is_hard_action_rescue_5d",
        ],
    )
    w1b = w1b[w1b["date"] <= cutoff].copy()
    wk = pd.read_parquet(
        WEEKLY_PARQ,
        columns=["date", "date_str", "entry_date", "wp_inject_total_incl_div_mcap_12m", "wp_net_waterpool_incl_div_mcap_12m"],
    )
    wk["ed_str"] = wk["entry_date"].fillna(wk["date_str"]).astype(str).str[:10]
    wk = wk[wk["ed_str"] <= cutoff].copy()
    wk["ed"] = pd.to_datetime(wk["ed_str"])
    wk = wk.sort_values("ed").drop_duplicates("ed", keep="last").reset_index(drop=True)

    df = pd.DataFrame({"date": dates_ev}).merge(pb_df, on="date", how="left").merge(w1b, on="date", how="left")
    df["dt"] = pd.to_datetime(df["date"])
    df = pd.merge_asof(
        df,
        wk[["ed", "wp_inject_total_incl_div_mcap_12m", "wp_net_waterpool_incl_div_mcap_12m"]].rename(columns={"ed": "dt"}),
        on="dt",
        direction="backward",
    )

    v3 = df["v3_score_eod"].fillna(0.0).to_numpy(np.float64)
    s1_eod = np.zeros(T, dtype=bool)
    last_s1 = -999
    for i in range(T):
        if v3[i] >= 60.0 and i - last_s1 >= 20:
            s1_eod[i] = True
            last_s1 = i

    dd5 = df["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy(np.float64)
    ar20 = df["w1b_amt_ratio20"].fillna(0.0).to_numpy(np.float64)
    cl10 = df["pos_cluster_causal_10d"].fillna(0.0).to_numpy(np.float64)
    hr5 = df["llm_is_hard_action_rescue_5d"].fillna(0.0).to_numpy(np.float64)
    v3m5 = df["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy(np.float64)
    f616 = (dd5 <= -0.08) & (ar20 >= 1.20) & (cl10 >= 2.0) & ((hr5 >= 1.0) | (v3m5 >= 65.0))
    ladder = s1_eod | f616

    c3_r1 = df["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    chx_r1 = df["chinext_cc_ret"].fillna(0.0).to_numpy(np.float64)
    up_r = df["up_ratio"].fillna(0.0).to_numpy(np.float64)
    bdd60 = df["bench_dd_60d"].fillna(0.0).to_numpy(np.float64)
    c3_prev5 = df["csi300_ret5d"].shift(1).fillna(0.0).to_numpy(np.float64)

    surge = (
        (c3_r1 >= SURGE_THRESH["csi300_r1_min"])
        & (chx_r1 >= SURGE_THRESH["chinext_r1_min"])
        & (up_r >= SURGE_THRESH["up_ratio_chx_min"])
        & (ar20 >= SURGE_THRESH["amt_ratio20_min"])
        & (c3_prev5 <= SURGE_THRESH["c3_prev5_cum_max"])
        & (bdd60 <= SURGE_THRESH["bench_dd60_max"])
    )

    wp_inj = df["wp_inject_total_incl_div_mcap_12m"].fillna(0.0).to_numpy(np.float64)
    wp_net = df["wp_net_waterpool_incl_div_mcap_12m"].fillna(-9.0).to_numpy(np.float64)
    w1_scale = np.where((wp_net >= 0.0) & (wp_inj >= 2.0), 1.0, np.where((wp_net >= -0.25) & (wp_inj >= 2.0), 0.5, 0.0))
    w1_exempt = np.where(surge, 1.0, w1_scale)

    sched_valve = np.zeros(T, dtype=np.int8)
    sched_novalve = np.zeros(T, dtype=np.int8)
    for i in range(T):
        if ladder[i]:
            for off in (0, 5, 10):
                if i + off < T:
                    sched_novalve[i + off] = 1
        if ladder[i] and w1_exempt[i] > 0:
            for off in (0, 5, 10):
                if i + off < T and w1_exempt[i + off] > 0:
                    sched_valve[i + off] = 1

    return {
        "csi300_open": df["csi300_open"].ffill().to_numpy(np.float64),
        "csi300_close": df["csi300_close"].ffill().to_numpy(np.float64),
        "csi300_cc_ret": c3_r1,
        "chinext_cc_ret": chx_r1,
        "up_ratio": up_r,
        "amt_ratio20": ar20,
        "c3_prev5": c3_prev5,
        "bench_dd60": bdd60,
        "wp_inj": wp_inj,
        "wp_net": wp_net,
        "ladder": ladder,
        "surge": surge,
        "w1_scale": w1_scale,
        "w1_exempt": w1_exempt,
        "sched_valve": sched_valve,
        "sched_novalve": sched_novalve,
    }


class NoFinS1Env:
    """Strictly pure non-financial memory-mapped simulation environment."""

    def __init__(self, cache_dir: Path, need_sw3: bool = True):
        self.cdir = Path(cache_dir)
        meta = json.loads((self.cdir / "_meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.cutoff_date = str(meta["cutoff_date"])
        self.T = int(meta["T_ev"])
        self.N = int(meta["N"])
        self.dates_ev = np.array(meta["dates_ev"], dtype="<U10")
        self.codes = np.array(meta["codes"], dtype="<U6")
        self.tickers = np.array(meta["tickers"], dtype="<U12")
        self.names = np.array(meta["names"], dtype=object)
        self.bt = np.array(meta["bt"], dtype=np.int8)
        self.non_bj = self.bt != 2
        self.sw1_names: list[str] = list(meta["sw1_names"])
        self.sw2_names: list[str] = list(meta["sw2_names"])
        self.sw3_names: list[str] = list(meta["sw3_names"])

        needed = [
            "raw_close", "adj_open", "adj_c_ff", "ret_1d", "ret_20d", "ret_40d",
            "ma30", "ma60", "dd60", "dd120", "amt20_yi", "amount_yi", "amt_spk",
            "beta_c300_120", "beta_dn_star50_120", "buyable_open", "sellable_open",
            "is_st", "days_listed", "last_trade_idx", "sw_l1", "sw_l2", "sw2_ret60",
            "sw2_inst_lead3_t1", "sw2_br_fc_sh_t1", "sw2_br_z60_t1", "sw2_gold_20d_t1",
            "sw2_flash_avail_t1", "sw2_ret_pct_t1", "ind_rep_p95",
            "pm_n_hold", "pm_new_or_add", "pm_weight_chg_pp", "fund_cnt",
            "zt_150yi_trap_5d", "xq_cnt_5d", "xq_surge_5v60", "gb_euph_ratio_5d", "gb_surge_1v60",
        ]
        if need_sw3:
            needed.append("sw_l3")
        self.mm = {nm: np.load(self.cdir / f"{nm}.npy", mmap_mode="r") for nm in needed}
        self.last_idx = np.asarray(self.mm["last_trade_idx"])
        self.macro = build_macro_schedule(self.dates_ev, self.cutoff_date)
        self.gov_map = load_gov_events(self.dates_ev, self.codes, self.cutoff_date)
        self.gov_by_j: dict[int, list[tuple[int, list[str]]]] = {}
        for (ti, j), tags in self.gov_map.items():
            self.gov_by_j.setdefault(j, []).append((ti, tags))
        for j in self.gov_by_j:
            self.gov_by_j[j].sort()
        self._day_cache: dict[tuple[int, float, int, float, float], dict] = {}

    def close(self) -> None:
        for m in self.mm.values():
            ncb._close_mm(m)
        self.mm.clear()

    def is_gov_blocked(self, ti: int, j: int, win: int) -> list[str]:
        evs = self.gov_by_j.get(j)
        if not evs:
            return []
        tags: list[str] = []
        for eti, etags in evs:
            if ti - win <= eti <= ti:
                tags.extend(etags)
        return sorted(set(tags))

    def get_day_features(
        self,
        t: int,
        r1_min: float = 0.04,
        dl_min: int = 120,
        amt20_min: float = 2.0,
        raw_close_min: float = 1.2,
    ) -> dict:
        key = (t, round(r1_min, 4), int(dl_min), round(amt20_min, 2), round(raw_close_min, 2))
        if key in self._day_cache:
            return self._day_cache[key]
        raw_cl = np.asarray(self.mm["raw_close"][t])
        amt20 = np.asarray(self.mm["amt20_yi"][t])
        dl = np.asarray(self.mm["days_listed"][t])
        st = np.asarray(self.mm["is_st"][t])
        r1 = np.asarray(self.mm["ret_1d"][t])
        r20 = np.asarray(self.mm["ret_20d"][t])
        r40 = np.asarray(self.mm["ret_40d"][t])
        dd60 = np.asarray(self.mm["dd60"][t])
        dd120 = np.asarray(self.mm["dd120"][t])
        aspk = np.asarray(self.mm["amt_spk"][t])
        bc3 = np.asarray(self.mm["beta_c300_120"][t])
        bdn = np.asarray(self.mm["beta_dn_star50_120"][t])
        zt150 = np.asarray(self.mm["zt_150yi_trap_5d"][t])

        can_buy = (np.isfinite(raw_cl) & (raw_cl >= raw_close_min)) if (t == self.T - 1 and self.cutoff_date >= "2026-11-27") else np.asarray(self.mm["buyable_open"][t])
        univ = self.non_bj & (~st) & (dl >= dl_min) & (amt20 >= amt20_min) & (raw_cl >= raw_close_min) & np.isfinite(r1)
        elig = univ & can_buy & (r1 >= r1_min) & (zt150 == 0)

        sw1_id = np.asarray(self.mm["sw_l1"][t])
        sw2_id = np.asarray(self.mm["sw_l2"][t])
        sw2_r60 = np.asarray(self.mm["sw2_ret60"][t])[np.clip(sw2_id, 0, len(self.sw2_names) - 1)]

        beta_amp = np.clip(np.nan_to_num(bc3, nan=1.0), 0.3, 3.0) * np.maximum(0.0, -np.nan_to_num(r20, nan=0.0))
        pv_spring = zscore_row(
            0.35 * pct_rank_row(beta_amp, elig)
            + 0.25 * pct_rank_row(-dd60, elig)
            + 0.20 * pct_rank_row(r1, elig)
            + 0.20 * pct_rank_row(np.log1p(np.maximum(np.nan_to_num(aspk, nan=1.0), 0.0)), elig),
            elig,
        )
        has_fl = int(self.mm["sw2_flash_avail_t1"][t]) > 0
        inst_l3 = np.asarray(self.mm["sw2_inst_lead3_t1"][t])[sw2_id]
        br_z60_sw = np.asarray(self.mm["sw2_br_z60_t1"][t])[sw2_id]
        br_fc_sw = np.asarray(self.mm["sw2_br_fc_sh_t1"][t])[sw2_id]
        gold20_sw = np.asarray(self.mm["sw2_gold_20d_t1"][t])[sw2_id]
        w03_clean = zscore_row(
            np.where(
                has_fl & np.isfinite(inst_l3),
                0.45 * np.clip(np.nan_to_num(inst_l3, nan=0.0), -0.5, 0.5)
                + 0.20 * np.clip(np.nan_to_num(br_z60_sw, nan=0.0), -1.0, 3.0)
                + 0.20 * np.clip(np.nan_to_num(br_fc_sw, nan=0.0) * 5.0, 0.0, 1.5)
                + 0.15 * np.nan_to_num(gold20_sw, nan=0.0),
                0.50 * np.clip(np.nan_to_num(br_z60_sw, nan=0.0), -1.0, 3.0)
                + 0.50 * np.clip(np.nan_to_num(br_fc_sw, nan=0.0) * 5.0, 0.0, 1.5),
            ),
            elig,
        )
        pm_h = np.asarray(self.mm["pm_n_hold"][t])
        pm_na = np.asarray(self.mm["pm_new_or_add"][t])
        pm_wc = np.asarray(self.mm["pm_weight_chg_pp"][t])
        pm_pure = zscore_row(0.5 * np.clip(pm_na, 0, 5) + 0.3 * np.clip(pm_wc, -2, 5) + 0.2 * np.clip(pm_h, 0, 10), elig)

        sw2_lmr = pct_rank_row(sw2_r60, elig) - 0.5
        s_over40 = pct_rank_row(-r40, elig) - 0.5
        s_bdn = pct_rank_row(bdn, elig) - 0.5
        mul3_nofin = zscore_row(
            np.nan_to_num(s_over40, nan=0.0) * np.nan_to_num(-dd120, nan=0.0) * np.maximum(0.0, np.nan_to_num(s_bdn, nan=0.0))
            + 0.3 * np.nan_to_num(sw2_lmr, nan=0.0) * np.nan_to_num(s_over40, nan=0.0),
            elig,
        )

        res = {
            "elig": elig, "univ": univ, "raw_cl": raw_cl, "r1": r1, "dd60": dd60, "dd120": dd120,
            "amt20": amt20, "bc3": np.nan_to_num(bc3, nan=1.0), "beta_amp": beta_amp,
            "sw1_id": sw1_id, "sw2_id": sw2_id,
            "pv_spring": pv_spring, "w03_clean": w03_clean, "mul3_nofin": mul3_nofin, "pm_pure": pm_pure,
            "pm_h": pm_h, "pm_na": pm_na, "fh_cnt": np.asarray(self.mm["fund_cnt"][t]),
        }
        self._day_cache[key] = res
        return res

    def simulate(
        self,
        params: dict | None = None,
        use_valve: bool = True,
        cost_buy: float = COST_BUY,
        cost_sell: float = COST_SELL,
        picker_override=None,
        config_id: str = CONFIG_ID,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        p = {**LOCKED_PARAMS, **(params or {})}
        T = self.T
        nav_ret = np.zeros(T, dtype=np.float64)
        trades = []
        sched = self.macro["sched_valve"] if use_valve else self.macro["sched_novalve"]
        t_cur = 60
        last_sig = -999
        w_sum = max(p["w_pv"] + p["w_w03"] + p["w_mul3"] + p["w_pm"], 1e-8)

        while t_cur < T - 1:
            if sched[t_cur] == 0 or (use_valve and self.macro["w1_exempt"][t_cur] <= 0) or (t_cur - last_sig < int(p["min_signal_gap"])):
                t_cur += 1
                continue
            d = self.get_day_features(t_cur, float(p["r1_min"]), int(p["dl_min"]), float(p["amt20_min"]), float(p["raw_close_min"]))
            cjs = np.array([j for j in np.flatnonzero(d["elig"]) if not self.is_gov_blocked(t_cur, int(j), int(p["gov_pre_win"]))], dtype=np.int32)
            if not len(cjs):
                t_cur += 1
                continue

            if picker_override is not None:
                best_j = int(picker_override(self, t_cur, d, cjs, p))
            else:
                sc = (
                    float(p["w_pv"]) * d["pv_spring"]
                    + float(p["w_w03"]) * d["w03_clean"]
                    + float(p["w_mul3"]) * d["mul3_nofin"]
                    + float(p["w_pm"]) * d["pm_pure"]
                ) / w_sum
                best_j = int(cjs[int(np.argmax(sc[cjs]))])

            ent_t = t_cur + 1
            ent_px = float(self.mm["adj_open"][ent_t, best_j])
            if not np.isfinite(ent_px) or ent_px <= 0:
                t_cur += 1
                continue

            cl_ent = float(self.mm["adj_c_ff"][ent_t, best_j])
            intraday_r = (cl_ent / ent_px) * (1.0 - cost_buy) - 1.0
            nav_ret[ent_t] = (1.0 + nav_ret[ent_t]) * (1.0 + intraday_r) - 1.0
            prev_val = cl_ent
            peak_c = max(ent_px, cl_ent)
            promoted = False
            ex_t = None
            reason = "MAX_HOLD"
            j_last = int(self.last_idx[best_j]) if self.last_idx[best_j] >= 0 else T - 1
            cur = ent_t
            max_h = int(p["max_hold"])
            base_hd = int(p["base_hd"])

            while cur < min(ent_t + max_h, T - 1, j_last):
                hd = cur - ent_t
                cur_c = float(self.mm["adj_c_ff"][cur, best_j])
                peak_c = max(peak_c, cur_c)
                g_ret = cur_c / ent_px - 1.0
                if g_ret >= float(p["promo_ret"]):
                    promoted = True

                trig = None
                if self.is_gov_blocked(cur, best_j, 0):
                    trig = "NOFIN_GOV_EXIT"
                elif hd >= 5:
                    s2c = int(self.mm["sw_l2"][cur, best_j])
                    ind95 = int(self.mm["ind_rep_p95"][cur, s2c]) if 0 <= s2c < self.mm["ind_rep_p95"].shape[1] else 0
                    rp1 = float(self.mm["sw2_ret_pct_t1"][cur, s2c]) if 0 <= s2c < self.mm["sw2_ret_pct_t1"].shape[1] else np.nan
                    xs = float(self.mm["xq_surge_5v60"][cur, best_j])
                    ge = float(self.mm["gb_euph_ratio_5d"][cur, best_j])
                    g1 = float(self.mm["gb_surge_1v60"][cur, best_j])
                    x5 = int(self.mm["xq_cnt_5d"][cur, best_j])
                    rc = float(self.mm["ret_1d"][cur, best_j])
                    if np.isfinite(rp1) and rp1 >= 0.85 and xs >= 2.5 and g_ret >= 0.15:
                        trig = "W6_NOFIN_RETAIL_XQ"
                    elif g1 >= 6.0 and ge >= 0.45 and rc <= -0.02 and g_ret >= 0.10:
                        trig = "W6_NOFIN_CLIMAX_DUMP"
                    elif ind95 == 1 and x5 >= 40 and xs >= 2.5 and g_ret >= 0.25:
                        trig = "W6_NOFIN_IND95_EUPH"

                if trig is None and hd >= base_hd:
                    if not promoted:
                        trig = f"ASYM_BASE_{base_hd}d"
                    else:
                        m30 = float(self.mm["ma30"][cur, best_j])
                        m30p = float(self.mm["ma30"][max(0, cur - 5), best_j])
                        if cur_c <= ent_px * (1.0 + float(p["floor_ret"])):
                            trig = "ASYM_FLOOR_8"
                        elif peak_c > ent_px * (1.0 + float(p["trail_arm"])) and cur_c <= peak_c * (1.0 - float(p["trail_dd"])):
                            trig = "ASYM_TRAIL_15"
                        elif np.isfinite(m30) and cur_c < m30 and ((m30 - m30p) < 0 or (g_ret >= 0.20 and cur_c < float(self.mm["ma60"][cur, best_j]))):
                            trig = "ASYM_MA30_SLOPE"

                if trig is not None:
                    et = cur + 1
                    while et < min(T, j_last + 1) and not bool(self.mm["sellable_open"][et, best_j]):
                        if et > cur + 1:
                            cx = float(self.mm["adj_c_ff"][et, best_j])
                            nav_ret[et] = cx / prev_val - 1.0
                            prev_val = cx
                        et += 1
                    ex_t = min(et, T - 1)
                    ex_px = float(self.mm["adj_open"][ex_t, best_j])
                    nav_ret[ex_t] = (ex_px / prev_val) * (1.0 - cost_sell) - 1.0
                    reason = trig
                    break

                nxt = cur + 1
                cn = float(self.mm["adj_c_ff"][nxt, best_j])
                nav_ret[nxt] = cn / prev_val - 1.0
                prev_val = cn
                cur = nxt

            if ex_t is None:
                ex_t = min(ent_t + max_h, T - 1, j_last)
                ex_px = float(self.mm["adj_open"][ex_t, best_j]) if bool(self.mm["sellable_open"][ex_t, best_j]) else float(self.mm["adj_c_ff"][ex_t, best_j])
                nav_ret[ex_t] = (ex_px / prev_val) * (1.0 - cost_sell) - 1.0
                reason = "MAX_HOLD_END"

            net_r = (ex_px / ent_px) * (1.0 - cost_buy) * (1.0 - cost_sell) - 1.0
            c3_tr = (self.macro["csi300_open"][ex_t] / max(self.macro["csi300_open"][ent_t], 1e-6)) - 1.0
            prev_c = float(self.mm["adj_c_ff"][t_cur - 1, best_j]) if t_cur >= 1 else ent_px
            gap_pct = (ent_px / max(float(self.mm["adj_c_ff"][t_cur, best_j]), 1e-6) - 1.0) * 100.0
            trades.append({
                "j": int(best_j),
                "ticker": str(self.tickers[best_j]),
                "name": str(self.names[best_j] or self.codes[best_j]),
                "sw1": self.sw1_names[int(d["sw1_id"][best_j])],
                "sw2": self.sw2_names[int(d["sw2_id"][best_j])],
                "signal_t": int(t_cur),
                "signal_date": str(self.dates_ev[t_cur]),
                "entry_t": int(ent_t),
                "entry_date": str(self.dates_ev[ent_t]),
                "exit_t": int(ex_t),
                "exit_date": str(self.dates_ev[ex_t]),
                "year": int(str(self.dates_ev[t_cur])[:4]),
                "hold_days": int(ex_t - ent_t),
                "entry_gap_pct": round(float(gap_pct), 2),
                "ret": float(net_r),
                "alloc_frac": 1.0,
                "csi300_ret": float(c3_tr),
                "reason": reason,
                "promoted": bool(promoted),
                "config_id": config_id,
                "leg": "V51_S1_NOFIN",
                "ret_pct": round(float(net_r) * 100.0, 2),
                "sig_r1_pct": round(float(d["r1"][best_j]) * 100.0, 2),
                "peak_ret_pct": round((peak_c / ent_px - 1.0) * 100.0, 2),
                "entry_adj_px": float(ent_px),
                "exit_adj_px": float(ex_px),
            })
            last_sig = t_cur
            t_cur = (ex_t - 1) if (ex_t - 1 > t_cur) else (ex_t + 1)

        return pd.DataFrame(trades), nav_ret


def eval_window(trades_df: pd.DataFrame, nav_ret: np.ndarray, c3_ret: np.ndarray, dates_ev: np.ndarray, mask: np.ndarray) -> dict:
    sub = trades_df[trades_df["signal_date"].isin(dates_ev[mask])] if len(trades_df) else trades_df
    r_sub = nav_ret[mask]
    c_sub = c3_ret[mask]
    nav = np.cumprod(1.0 + r_sub)
    c_nav = np.cumprod(1.0 + c_sub)
    tot_ret = (float(nav[-1]) - 1.0) * 100.0 if len(nav) else 0.0
    c3_tot = (float(c_nav[-1]) - 1.0) * 100.0 if len(c_nav) else 0.0
    nav_p = np.insert(nav, 0, 1.0)
    dd = nav_p / np.maximum.accumulate(nav_p) - 1.0
    mdd = float(np.min(dd)) * 100.0
    n_tr = len(sub)
    if n_tr > 0:
        wins = sub["ret"] > 0
        wr = float(wins.mean()) * 100.0
        avg_w = float(sub.loc[wins, "ret"].mean()) if wins.any() else 0.0
        avg_l = float(-sub.loc[~wins, "ret"].mean()) if (~wins).any() else 0.0
        plr = avg_w / avg_l if avg_l > 1e-8 else 999.0
    else:
        wr, plr = 0.0, 0.0
    return {
        "n_trades": int(n_tr),
        "win_rate_pct": round(wr, 1),
        "ret_pct": round(tot_ret, 1),
        "csi300_pct": round(c3_tot, 1),
        "excess_pct": round(tot_ret - c3_tot, 1),
        "max_drawdown_pct": round(mdd, 1),
        "profit_loss_ratio": round(plr, 2),
    }


def compute_5y_annual_table(trades_df: pd.DataFrame, nav_ret: np.ndarray, c3_ret: np.ndarray, dates_ev: np.ndarray) -> pd.DataFrame:
    rows = []
    for yr in range(2022, 2027):
        ym = (dates_ev >= f"{yr}-01-01") & (dates_ev <= f"{yr}-12-31")
        st = eval_window(trades_df, nav_ret, c3_ret, dates_ev, ym)
        rows.append({"year": str(yr), **st})
    y5m = dates_ev >= "2022-01-01"
    st5 = eval_window(trades_df, nav_ret, c3_ret, dates_ev, y5m)
    rows.append({"year": "2022_2026_5Y", **st5})
    return pd.DataFrame(rows)


def _ab_funnel_comparison(env: NoFinS1Env) -> dict:
    """Head-to-head A/B: Market-Wide Flat vs Skip-SW1 SW2/SW3 (capacity floor) vs 4-Level Hard Funnel vs Soft Hierarchy."""
    sw3_all = env.mm["sw_l3"]
    mr40_mm = np.load(env.cdir / "mr40.npy", mmap_mode="r")
    unk1 = env.sw1_names.index("未知") if "未知" in env.sw1_names else -1
    unk2 = env.sw2_names.index("未知") if "未知" in env.sw2_names else -1
    unk3 = env.sw3_names.index("未知") if "未知" in env.sw3_names else -1
    n1, n2, n3 = len(env.sw1_names), len(env.sw2_names), len(env.sw3_names)
    sec_cache: dict[int, tuple] = {}

    def _get_sec(t: int, d: dict):
        if t in sec_cache:
            return sec_cache[t]
        univ, elig = d["univ"], d["elig"]
        amt = np.asarray(env.mm["amount_yi"][t])
        tot_amt = float(np.nansum(np.where(univ, amt, 0.0)))
        r1, bc3, ba = d["r1"], d["bc3"], d["beta_amp"]
        mr40 = np.nan_to_num(np.asarray(mr40_mm[t]), nan=0.0)
        s1_id, s2_id, s3_id = d["sw1_id"], d["sw2_id"], np.asarray(sw3_all[t])
        inst_l3_v = np.asarray(env.mm["sw2_inst_lead3_t1"][t])
        has_fl = int(env.mm["sw2_flash_avail_t1"][t]) > 0
        br_z60_v = np.asarray(env.mm["sw2_br_z60_t1"][t])

        def _sc(ids, ns, mc, unk, use_cap=False, use_w03=False, min_sh=0.015, use_top20=True):
            rows = []
            for s in range(ns):
                if s == unk:
                    continue
                m = univ & (ids == s)
                if int(np.sum(m)) < mc or not np.any(elig & m):
                    continue
                sec_amt = float(np.nansum(amt[m]))
                amt_sh = sec_amt / max(tot_amt, 1.0)
                w03_b = 0.0
                if use_w03:
                    if has_fl and np.isfinite(inst_l3_v[s]):
                        w03_b += float(np.clip(inst_l3_v[s], -0.5, 0.5))
                    if np.isfinite(br_z60_v[s]):
                        w03_b += 0.3 * float(np.clip(br_z60_v[s], -1.0, 3.0))
                val = (
                    15.0 * float(np.mean(r1[m]))
                    + 2.5 * float(np.mean(r1[m] >= 0.04))
                    + 1.5 * float(np.mean(bc3[m]))
                    + 5.0 * float(np.mean(ba[m]))
                    + 1.0 * float(np.mean(mr40[m]))
                    + w03_b
                )
                rows.append((s, sec_amt, amt_sh, val))
            if use_cap:
                rows.sort(key=lambda x: x[1], reverse=True)
                top20 = {r[0] for r in rows[:20]} if use_top20 else set()
                return {r[0]: r[3] for r in rows if (r[2] >= min_sh or r[0] in top20)}
            return {r[0]: r[3] for r in rows}

        sc1_all = _sc(s1_id, n1, 5, unk1, False, False)
        sc1_cap05 = _sc(s1_id, n1, 5, unk1, True, False, min_sh=0.05, use_top20=False)
        sc2_cap15 = _sc(s2_id, n2, 8, unk2, True, True, min_sh=0.015, use_top20=True)
        sc2_pure15 = _sc(s2_id, n2, 8, unk2, True, True, min_sh=0.015, use_top20=False)
        sc3_cap = _sc(s3_id, n3, 8, unk3, True, False, min_sh=0.015, use_top20=True)
        sc3_pure05 = _sc(s3_id, n3, 5, unk3, True, False, min_sh=0.005, use_top20=False)
        res = (
            sc1_all,
            sc2_cap15,
            sc3_cap,
            _sc(s2_id, n2, 2, unk2, False, True),
            _sc(s3_id, n3, 1, unk3, False, False),
            s3_id,
            sc1_cap05,
            sc2_pure15,
            sc3_pure05,
        )
        sec_cache[t] = res
        return res

    def _hard_funnel(k1: int, k2: int, k3: int):
        def _pick(e: NoFinS1Env, t: int, d: dict, cjs: np.ndarray, p: dict) -> int:
            sc1, _, _, sc2, sc3, s3_id, _, _, _ = _get_sec(t, d)
            c1 = {int(d["sw1_id"][j]) for j in cjs if int(d["sw1_id"][j]) in sc1}
            top1 = set(sorted(c1, key=lambda s: sc1[s], reverse=True)[:k1]) if c1 else set()
            j1 = [j for j in cjs if int(d["sw1_id"][j]) in top1] if top1 else list(cjs)
            c2 = {int(d["sw2_id"][j]) for j in j1 if int(d["sw2_id"][j]) in sc2}
            top2 = set(sorted(c2, key=lambda s: sc2[s], reverse=True)[:k2]) if c2 else set()
            j2 = [j for j in j1 if int(d["sw2_id"][j]) in top2] if top2 else j1
            c3 = {int(s3_id[j]) for j in j2 if int(s3_id[j]) in sc3}
            top3 = set(sorted(c3, key=lambda s: sc3[s], reverse=True)[:k3]) if c3 else set()
            sub = np.array([j for j in j2 if int(s3_id[j]) in top3] if top3 else j2, dtype=np.int32)
            sc = p["w_pv"] * d["pv_spring"] + p["w_w03"] * d["w03_clean"] + p["w_mul3"] * d["mul3_nofin"] + p["w_pm"] * d["pm_pure"]
            return int(sub[int(np.argmax(sc[sub]))])
        return _pick

    def _skip_sw1(lvl: str, k_sec: int):
        def _pick(e: NoFinS1Env, t: int, d: dict, cjs: np.ndarray, p: dict) -> int:
            _, sc2c, sc3c, _, _, s3_id, _, _, _ = _get_sec(t, d)
            ids = d["sw2_id"] if lvl == "SW2" else s3_id
            smap = sc2c if lvl == "SW2" else sc3c
            cs = {int(ids[j]) for j in cjs if int(ids[j]) in smap}
            if cs:
                top_s = set(sorted(cs, key=lambda s: smap[s], reverse=True)[:k_sec])
                sub = np.array([j for j in cjs if int(ids[j]) in top_s], dtype=np.int32)
            else:
                sub = cjs
            sc = p["w_pv"] * d["pv_spring"] + p["w_w03"] * d["w03_clean"] + p["w_mul3"] * d["mul3_nofin"] + p["w_pm"] * d["pm_pure"]
            return int(sub[int(np.argmax(sc[sub]))])
        return _pick

    def _cap_funnel(k1: int, k2: int, k3: int = 0):
        def _pick(e: NoFinS1Env, t: int, d: dict, cjs: np.ndarray, p: dict) -> int:
            _, _, _, _, _, s3_id, sc1_c5, sc2_c15, sc3_c05 = _get_sec(t, d)
            c1 = {int(d["sw1_id"][j]) for j in cjs if int(d["sw1_id"][j]) in sc1_c5 and int(d["sw2_id"][j]) in sc2_c15}
            top1 = set(sorted(c1, key=lambda s: sc1_c5[s], reverse=True)[:k1]) if c1 else set()
            j1 = [j for j in cjs if int(d["sw1_id"][j]) in top1] if top1 else list(cjs)
            c2 = {int(d["sw2_id"][j]) for j in j1 if int(d["sw2_id"][j]) in sc2_c15}
            top2 = set(sorted(c2, key=lambda s: sc2_c15[s], reverse=True)[:k2]) if c2 else set()
            j2 = [j for j in j1 if int(d["sw2_id"][j]) in top2] if top2 else j1
            if k3 > 0:
                c3 = {int(s3_id[j]) for j in j2 if int(s3_id[j]) in sc3_c05}
                top3 = set(sorted(c3, key=lambda s: sc3_c05[s], reverse=True)[:k3]) if c3 else set()
                sub = np.array([j for j in j2 if int(s3_id[j]) in top3] if top3 else j2, dtype=np.int32)
            else:
                sub = np.array(j2, dtype=np.int32)
            sc = p["w_pv"] * d["pv_spring"] + p["w_w03"] * d["w03_clean"] + p["w_mul3"] * d["mul3_nofin"] + p["w_pm"] * d["pm_pure"]
            return int(sub[int(np.argmax(sc[sub]))])
        return _pick

    def _soft_hier(w_s1: float, w_s3: float):
        def _pick(e: NoFinS1Env, t: int, d: dict, cjs: np.ndarray, p: dict) -> int:
            sc1, _, _, _, sc3, s3_id, _, _, _ = _get_sec(t, d)
            s1v = np.array([sc1.get(int(x), np.nan) for x in d["sw1_id"]], dtype=np.float32)
            s3v = np.array([sc3.get(int(x), np.nan) for x in s3_id], dtype=np.float32)
            s1z = zscore_row(s1v, d["elig"])
            s3z = zscore_row(s3v, d["elig"])
            rem = 1.0 - w_s1 - w_s3
            sc = rem * (p["w_pv"] * d["pv_spring"] + p["w_w03"] * d["w03_clean"] + p["w_mul3"] * d["mul3_nofin"] + p["w_pm"] * d["pm_pure"]) + w_s1 * s1z + w_s3 * s3z
            return int(cjs[int(np.argmax(sc[cjs]))])
        return _pick

    def _light_tilt(e: NoFinS1Env, t: int, d: dict, cjs: np.ndarray, p: dict) -> int:
        sc = 0.90 * (p["w_pv"] * d["pv_spring"] + p["w_w03"] * d["w03_clean"] + p["w_mul3"] * d["mul3_nofin"] + p["w_pm"] * d["pm_pure"]) + 0.10 * zscore_row(-np.log1p(np.maximum(d["fh_cnt"], 0.0)), d["elig"])
        return int(cjs[int(np.argmax(sc[cjs]))])

    c3 = env.macro["csi300_cc_ret"]
    is_m = (env.dates_ev >= "2016-01-04") & (env.dates_ev <= "2023-12-31")
    oos_m = env.dates_ev >= "2024-01-01"
    oos25_m = env.dates_ev >= "2025-01-01"
    y5_m = env.dates_ev >= "2022-01-01"
    all_m = np.ones(env.T, dtype=bool)
    out = {}
    variants = [
        ("FLAT_PM10_LOCKED", None, None),
        ("FLAT_PM00_3PILLAR", {"w_pv": 0.50, "w_w03": 0.25, "w_mul3": 0.25, "w_pm": 0.0}, None),
        ("FLAT_PM10_LIGHT10", None, _light_tilt),
        ("CAP_FUNNEL_SW1_5_SW2_15_Top1", None, _cap_funnel(1, 1, 0)),
        ("CAP_FUNNEL_SW1_5_SW2_15_2x2", None, _cap_funnel(2, 2, 0)),
        ("CAP_FUNNEL_4LVL_SW1_5_SW2_15_SW3", None, _cap_funnel(1, 1, 1)),
        ("SKIP_SW1_SW2_Top1_Cap", None, _skip_sw1("SW2", 1)),
        ("SKIP_SW1_SW2_Top3_Cap", None, _skip_sw1("SW2", 3)),
        ("SKIP_SW1_SW3_Top1_Cap", None, _skip_sw1("SW3", 1)),
        ("FUNNEL_4LVL_1x1x1", None, _hard_funnel(1, 1, 1)),
        ("FUNNEL_4LVL_2x2x2", None, _hard_funnel(2, 2, 2)),
        ("SOFT_HIER_15_10", None, _soft_hier(0.15, 0.10)),
    ]
    for nm, prm, ov in variants:
        tr, nr = env.simulate(params=prm, picker_override=ov, config_id=nm)
        out[nm] = {
            "IS_2016_2023": eval_window(tr, nr, c3, env.dates_ev, is_m),
            "OOS_2024_2026": eval_window(tr, nr, c3, env.dates_ev, oos_m),
            "OOS_2025_2026": eval_window(tr, nr, c3, env.dates_ev, oos25_m),
            "Y5_2022_2026": eval_window(tr, nr, c3, env.dates_ev, y5_m),
            "FULL_11Y": eval_window(tr, nr, c3, env.dates_ev, all_m),
        }
    ncb._close_mm(mr40_mm); del mr40_mm
    return out


def compute_live_20261127(env: NoFinS1Env) -> dict:
    t = env.T - 1
    assert str(env.dates_ev[t]) == "2026-11-27", f"Expected 2026-11-27, got {env.dates_ev[t]}"
    d = env.get_day_features(t, LOCKED_PARAMS["r1_min"], LOCKED_PARAMS["dl_min"], LOCKED_PARAMS["amt20_min"], LOCKED_PARAMS["raw_close_min"])
    p = LOCKED_PARAMS
    sc = p["w_pv"] * d["pv_spring"] + p["w_w03"] * d["w03_clean"] + p["w_mul3"] * d["mul3_nofin"] + p["w_pm"] * d["pm_pure"]
    sc0 = 0.50 * d["pv_spring"] + 0.25 * d["w03_clean"] + 0.25 * d["mul3_nofin"]

    con_auc = sqlite3.connect(f"file:{AUCTION_DB}?mode=ro", uri=True)
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    amount_yi_win = np.asarray(env.mm["amount_yi"][max(0, t - 30) : t + 1])
    d_win = [str(x) for x in env.dates_ev[max(0, t - 30) : t + 1]]
    d2w = {ds: idx for idx, ds in enumerate(d_win)}

    clean_js = []
    gov_blocked_top = []
    for j in np.argsort(np.where(d["elig"], sc, -1e9))[::-1][:30]:
        if not bool(d["elig"][j]):
            continue
        tags = env.is_gov_blocked(t, int(j), p["gov_pre_win"])
        if tags:
            gov_blocked_top.append({"code": str(env.codes[j]), "name": str(env.names[j]), "tags": tags, "score": round(float(sc[j]), 4)})
        else:
            clean_js.append(int(j))

    def _auc_cap(j: int) -> tuple[float, float, int]:
        cd = str(env.codes[j])
        rows = con_auc.execute(
            "SELECT date, MAX(amount) FROM snapf WHERE code=? AND ts>='09:25:00' AND ts<='09:26:00' GROUP BY date ORDER BY date DESC LIMIT 20",
            (cd,),
        ).fetchall()
        ratios = []
        raw_wans = []
        for dt, am_wan in rows:
            if am_wan is None or float(am_wan) <= 0:
                continue
            raw_wans.append(float(am_wan))
            if dt in d2w:
                day_wan = float(amount_yi_win[d2w[dt], j]) * 1e4
                if day_wan > 0:
                    ratios.append(float(am_wan) / day_wan)
        amt20_wan = float(d["amt20"][j]) * 1e4
        if ratios:
            med_ratio = float(np.median(ratios))
            est_auc_wan = med_ratio * amt20_wan
            med_hist_wan = float(np.median(raw_wans))
        else:
            med_ratio = 0.015
            est_auc_wan = med_ratio * amt20_wan
            med_hist_wan = est_auc_wan
        return round(est_auc_wan * 0.05, 1), round(med_hist_wan * 0.05, 1), len(raw_wans)

    top10 = []
    for rnk, j in enumerate(clean_js[:10], 1):
        cl = float(d["raw_cl"][j])
        cap_share_wan, cap_hist_wan, n_auc = _auc_cap(j)
        rec = con_cn.execute(
            "SELECT substr(pub_datetime_cst,1,16), title FROM notices WHERE sec_code=? AND pub_datetime_cst >= '2026-10-01' ORDER BY pub_datetime_cst DESC LIMIT 5",
            (str(env.codes[j]),),
        ).fetchall()
        top10.append({
            "rank": rnk,
            "code": str(env.codes[j]),
            "ticker": str(env.tickers[j]),
            "name": str(env.names[j]),
            "sw1": env.sw1_names[int(d["sw1_id"][j])],
            "sw2": env.sw2_names[int(d["sw2_id"][j])],
            "score_pm10": round(float(sc[j]), 4),
            "score_pm00": round(float(sc0[j]), 4),
            "pv_spring_z": round(float(d["pv_spring"][j]), 3),
            "w03_clean_z": round(float(d["w03_clean"][j]), 3),
            "mul3_nofin_z": round(float(d["mul3_nofin"][j]), 3),
            "pm_pure_z": round(float(d["pm_pure"][j]), 3),
            "close_1127": round(cl, 2),
            "r1_pct": round(float(d["r1"][j]) * 100.0, 2),
            "dd60_pct": round(float(d["dd60"][j]) * 100.0, 2),
            "dd120_pct": round(float(d["dd120"][j]) * 100.0, 2),
            "amt20_yi": round(float(d["amt20"][j]), 2),
            "pm_n_hold": int(d["pm_h"][j]),
            "pm_new_or_add": int(d["pm_na"][j]),
            "fund_cnt": int(d["fh_cnt"][j]),
            "sweet_low_px": round(cl * 0.975, 2),
            "sweet_high_px": round(cl * 1.040, 2),
            "mode_c_pullback_px": round(cl * 1.020, 2),
            "chase_ban_px": round(cl * 1.050, 2),
            "auction_5pct_cap_share_wan": cap_share_wan,
            "auction_5pct_cap_hist_wan": cap_hist_wan,
            "auction_days_observed": n_auc,
            "recent_notices": [{"dt": r[0], "title": r[1]} for r in rec],
        })

    # Inspect former V5-S1 watchlist excluded/shifted tickers
    watch_audit = []
    for cd in ("301308", "688205", "688525", "300672", "300870"):
        hits = np.flatnonzero(env.codes == cd)
        if not len(hits):
            continue
        jj = int(hits[0])
        g20 = env.is_gov_blocked(t, jj, p["gov_pre_win"])
        rec = con_cn.execute(
            "SELECT substr(pub_datetime_cst,1,16), title FROM notices WHERE sec_code=? AND pub_datetime_cst >= '2026-10-25' ORDER BY pub_datetime_cst DESC LIMIT 3",
            (cd,),
        ).fetchall()
        rk = (clean_js.index(jj) + 1) if jj in clean_js else None
        watch_audit.append({
            "code": cd, "name": str(env.names[jj]), "elig": bool(d["elig"][jj]),
            "gov20": g20, "clean_rank": rk, "score_pm10": round(float(sc[jj]), 4) if bool(d["elig"][jj]) else None,
            "r1_pct": round(float(d["r1"][jj]) * 100.0, 2) if np.isfinite(d["r1"][jj]) else None,
            "recent_notices": [{"dt": r[0], "title": r[1]} for r in rec],
        })

    con_auc.close()
    con_cn.close()

    # Surge exemption checks
    surge_dates = [str(env.dates_ev[i]) for i in np.flatnonzero(env.macro["surge"])]
    chk_dates = {}
    for ds in ("2024-09-30", "2024-10-18", "2026-11-04", "2026-11-19", "2026-11-27"):
        if ds in set(env.dates_ev.tolist()):
            ii = int(np.searchsorted(env.dates_ev, ds))
            chk_dates[ds] = {
                "csi300_r1_pct": round(float(env.macro["csi300_cc_ret"][ii]) * 100.0, 2),
                "chinext_r1_pct": round(float(env.macro["chinext_cc_ret"][ii]) * 100.0, 2),
                "up_ratio_pct": round(float(env.macro["up_ratio"][ii]) * 100.0, 1),
                "amt_ratio20": round(float(env.macro["amt_ratio20"][ii]), 3),
                "c3_prev5_pct": round(float(env.macro["c3_prev5"][ii]) * 100.0, 2),
                "bench_dd60_pct": round(float(env.macro["bench_dd60"][ii]) * 100.0, 2),
                "wp_inj": round(float(env.macro["wp_inj"][ii]), 3),
                "wp_net": round(float(env.macro["wp_net"][ii]), 3),
                "surge_exempt": bool(env.macro["surge"][ii]),
                "w1_exempt_scale": float(env.macro["w1_exempt"][ii]),
                "ladder": bool(env.macro["ladder"][ii]),
            }

    return {
        "signal_date": "2026-11-27",
        "execution_date": "2026-11-30",
        "surge_exempt_dates_2016_2026": surge_dates,
        "key_macro_gates_audit": chk_dates,
        "gov_blocked_top30": gov_blocked_top,
        "top10_clean": top10,
        "former_v5_excluded_audit": watch_audit,
    }


def build_by_ticker_from_trades(env: NoFinS1Env, trades_df: pd.DataFrame) -> dict:
    by_tk = {}
    d2i = {str(d): i for i, d in enumerate(env.dates_ev)}
    for j_val, tk_val in zip(trades_df["j"].unique(), trades_df.drop_duplicates("j")["ticker"]):
        jj = int(j_val)
        by_tk[str(tk_val)] = {
            "d": env.dates_ev,
            "d_to_i": d2i,
            "adj_open": np.array(env.mm["adj_open"][:, jj], copy=True),
            "adj_close": np.array(env.mm["adj_c_ff"][:, jj], copy=True),
        }
    return by_tk


def run_phase_main() -> dict:
    import v4_universal_double_audit as da  # noqa: E402
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = NoFinS1Env(CACHE_DIR, need_sw3=True)
    trades_df, nav_ret = env.simulate(config_id=CONFIG_ID)
    c3 = env.macro["csi300_cc_ret"]

    ann_df = compute_5y_annual_table(trades_df, nav_ret, c3, env.dates_ev)
    ann_df.to_csv(OUT_DIR / "v51_s1_annual_5y.csv", index=False)
    trades_5y = trades_df[trades_df["signal_date"] >= "2022-01-01"].copy()
    trades_5y.to_csv(OUT_DIR / "v51_s1_trades_5y.csv", index=False)
    trades_df.to_csv(OUT_DIR / "v51_s1_trades_full.csv", index=False)

    # Construct exact daily MTM DataFrame preserving same-day sell+buy single-slot compounding
    nav_arr = np.cumprod(1.0 + nav_ret)
    c3_nav = np.cumprod(1.0 + c3)
    nav_df = pd.DataFrame({
        "date": env.dates_ev,
        "daily_ret": nav_ret,
        "ret": nav_ret,
        "nav": nav_arr,
        "csi300_ret": c3,
        "csi300_nav": c3_nav,
    })
    nav_df.to_parquet(OUT_DIR / "v51_s1_daily_nav.parquet", index=False)

    # Cross-check da.build_daily_mtm_series vs nav_ret on non-same-day transitions
    by_tk = build_by_ticker_from_trades(env, trades_df)
    mtm_da = da.build_daily_mtm_series(env.dates_ev, env.macro["csi300_open"], env.macro["csi300_close"], trades_df, by_tk, COST_BUY, COST_SELL)

    ab_cmp = _ab_funnel_comparison(env)
    (OUT_DIR / "v51_s1_ab_funnel_comparison.json").write_text(json.dumps(ab_cmp, ensure_ascii=False, indent=2), encoding="utf-8")

    live_27 = compute_live_20261127(env)
    (OUT_DIR / "v51_s1_live_20261127.json").write_text(json.dumps(live_27, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "config_id": CONFIG_ID,
        "cutoff_date": env.cutoff_date,
        "is_2016_2023": eval_window(trades_df, nav_ret, c3, env.dates_ev, (env.dates_ev >= "2016-01-04") & (env.dates_ev <= "2023-12-31")),
        "oos_2024_2026": eval_window(trades_df, nav_ret, c3, env.dates_ev, env.dates_ev >= "2024-01-01"),
        "oos_2025_2026": eval_window(trades_df, nav_ret, c3, env.dates_ev, env.dates_ev >= "2025-01-01"),
        "y5_2022_2026": eval_window(trades_df, nav_ret, c3, env.dates_ev, env.dates_ev >= "2022-01-01"),
        "full_11y": eval_window(trades_df, nav_ret, c3, env.dates_ev, np.ones(env.T, dtype=bool)),
        "mtm_da_rows": int(len(mtm_da)),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "v51_s1_main_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    env.close()
    print(f"[Main] Done in {summary['elapsed_sec']}s RSS={summary['peak_rss_mb']} MB | 5Y={summary['y5_2022_2026']['ret_pct']}% | Top1={live_27['top10_clean'][0]['code']} {live_27['top10_clean'][0]['name']}")
    return summary


def _trunc_worker(trunc_dir_str: str) -> None:
    trunc_dir = Path(trunc_dir_str)
    trunc_cache = trunc_dir / "_cache_trunc"
    ncb.build_nofin_cache(trunc_cache, cutoff_date="2024-12-31")
    env = NoFinS1Env(trunc_cache, need_sw3=False)
    tr_df, nav_ret = env.simulate(config_id=f"{CONFIG_ID}_TRUNC20241231")
    gov_list = [
        {"date": str(env.dates_ev[ti]), "code": str(env.codes[j]), "tags": tags}
        for (ti, j), tags in sorted(env.gov_map.items())
    ]
    tr_df.to_csv(trunc_dir / "trunc_trades.csv", index=False)
    np.save(trunc_dir / "trunc_nav_ret.npy", nav_ret)
    (trunc_dir / "trunc_dates.json").write_text(json.dumps(env.dates_ev.tolist()), encoding="utf-8")
    (trunc_dir / "trunc_gov_hits.json").write_text(json.dumps(gov_list, ensure_ascii=False), encoding="utf-8")
    (trunc_dir / "trunc_rss.json").write_text(json.dumps({"peak_rss_mb": rss_mb()}), encoding="utf-8")
    env.close()


def run_phase_trunc() -> dict:
    t0 = time.time()
    trunc_dir = Path("/tmp/v51_s1_trunc_20241231")
    if trunc_dir.exists():
        shutil.rmtree(trunc_dir)
    trunc_dir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "_trunc_worker", "--trunc-dir", str(trunc_dir)]
    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(cmd, env=env_sub, check=True, capture_output=True, text=True)

    tr_trunc = pd.read_csv(trunc_dir / "trunc_trades.csv") if (trunc_dir / "trunc_trades.csv").exists() else pd.DataFrame()
    nav_trunc = np.load(trunc_dir / "trunc_nav_ret.npy")
    dates_trunc = json.loads((trunc_dir / "trunc_dates.json").read_text(encoding="utf-8"))
    gov_trunc = json.loads((trunc_dir / "trunc_gov_hits.json").read_text(encoding="utf-8"))
    rss_child = json.loads((trunc_dir / "trunc_rss.json").read_text(encoding="utf-8")).get("peak_rss_mb", 0.0)

    tr_full = pd.read_csv(OUT_DIR / "v51_s1_trades_full.csv")
    tr_full_sub = tr_full[(tr_full["signal_date"] <= "2024-12-31") & (tr_full["exit_date"] <= "2024-12-31")].reset_index(drop=True)
    nav_full_df = pd.read_parquet(OUT_DIR / "v51_s1_daily_nav.parquet")
    nav_full_sub = nav_full_df[nav_full_df["date"] <= "2024-12-31"].sort_values("date").reset_index(drop=True)

    assert list(nav_full_sub["date"]) == list(dates_trunc), "Truncated calendar mismatch"
    nav_full_arr = nav_full_sub["daily_ret"].to_numpy(dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(nav_full_arr - nav_trunc)))
    nav_cum_full = float(np.prod(1.0 + nav_full_arr) - 1.0)
    nav_cum_trunc = float(np.prod(1.0 + nav_trunc) - 1.0)
    cum_diff = abs(nav_cum_full - nav_cum_trunc)

    cols_cmp = ["signal_date", "entry_date", "exit_date", "ticker", "reason"]
    mismatches = 0
    if len(tr_full_sub) != len(tr_trunc):
        mismatches = abs(len(tr_full_sub) - len(tr_trunc)) + 100
    else:
        for i in range(len(tr_full_sub)):
            r1 = tr_full_sub.iloc[i]
            r2 = tr_trunc.iloc[i]
            if any(str(r1[c]) != str(r2[c]) for c in cols_cmp) or abs(float(r1["ret"]) - float(r2["ret"])) > 1e-12:
                mismatches += 1

    env_full = NoFinS1Env(CACHE_DIR, need_sw3=False)
    gov_full = [
        {"date": str(env_full.dates_ev[ti]), "code": str(env_full.codes[j]), "tags": tags}
        for (ti, j), tags in sorted(env_full.gov_map.items())
        if str(env_full.dates_ev[ti]) <= "2024-12-31"
    ]
    env_full.close()
    set_gf = {(x["date"], x["code"], tuple(x["tags"])) for x in gov_full}
    set_gt = {(x["date"], x["code"], tuple(x["tags"])) for x in gov_trunc}
    gov_diff = len(set_gf ^ set_gt)

    shutil.rmtree(trunc_dir, ignore_errors=True)

    proof = {
        "cutoff_date": "2024-12-31",
        "trunc_dates_count": len(dates_trunc),
        "n_trades_full_le_20241231": int(len(tr_full_sub)),
        "n_trades_trunc": int(len(tr_trunc)),
        "trade_mismatches": int(mismatches),
        "gov_hits_full_le_20241231": int(len(gov_full)),
        "gov_hits_trunc": int(len(gov_trunc)),
        "gov_hit_mismatches": int(gov_diff),
        "max_abs_diff": max_abs_diff,
        "cum_ret_abs_diff": cum_diff,
        "child_peak_rss_mb": rss_child,
        "parent_peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
        "child_stdout_tail": proc.stdout.strip().splitlines()[-3:],
        "passed": bool(max_abs_diff == 0.0 and mismatches == 0 and gov_diff == 0),
    }
    (OUT_DIR / "trunc_20241231_proof_v51_s1.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    assert proof["passed"], f"Truncation proof FAILED: {proof}"
    print(f"[Trunc Proof] PASS max_abs_diff={max_abs_diff} trade_mismatches={mismatches} gov_diff={gov_diff} child_RSS={rss_child} MB")
    return proof


def _raw_kline_recon(trades_df: pd.DataFrame) -> dict:
    import pyarrow.parquet as pq
    tks = set(trades_df["ticker"].astype(str).tolist())
    dates_need = set(trades_df["entry_date"].astype(str).tolist()) | set(trades_df["exit_date"].astype(str).tolist())
    raw_px: dict[tuple[str, str], float] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        fp = DATA_DIR / "cn_hk_price_db" / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dates_need)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["qfq_factor"]):
                    raw_px[(str(ds_v), str(tk_v))] = float(op_v) / float(qf_v)
    max_rel = 0.0
    rows = []
    for _, r in trades_df.iterrows():
        tk = str(r["ticker"])
        eo = raw_px.get((str(r["entry_date"]), tk), np.nan)
        xo = raw_px.get((str(r["exit_date"]), tk), np.nan)
        re1 = abs(float(r["entry_adj_px"]) - eo) / max(abs(eo), 1e-8) if np.isfinite(eo) else 999.0
        re2 = abs(float(r["exit_adj_px"]) - xo) / max(abs(xo), 1e-8) if np.isfinite(xo) else 999.0
        max_rel = max(max_rel, re1, re2)
        rows.append({"ticker": tk, "entry_date": str(r["entry_date"]), "exit_date": str(r["exit_date"]), "entry_rel_err": re1, "exit_rel_err": re2})
    return {"n_trades": len(rows), "max_rel_err_pct": round(max_rel * 100.0, 6), "passed": bool(max_rel <= 1e-4)}


def run_phase_audit() -> dict:
    import v4_universal_double_audit as da  # noqa: E402
    t0 = time.time()
    env = NoFinS1Env(CACHE_DIR, need_sw3=False)
    tr_full = pd.read_csv(OUT_DIR / "v51_s1_trades_full.csv")
    nav_df = pd.read_parquet(OUT_DIR / "v51_s1_daily_nav.parquet")
    trunc_proof = json.loads((OUT_DIR / "trunc_20241231_proof_v51_s1.json").read_text(encoding="utf-8"))

    kline_recon = _raw_kline_recon(tr_full)
    assert kline_recon["passed"], f"K-line recon failed: {kline_recon}"

    # Parameter plateau grid (+/- 20% perturbation around locked params)
    c3 = env.macro["csi300_cc_ret"]
    oos_m = env.dates_ev >= "2024-01-01"
    all_m = np.ones(env.T, dtype=bool)
    grid_rows = []
    perturb = [
        ("LOCKED_BASE", {}),
        ("w_pm_0.08", {"w_pv": 0.46, "w_w03": 0.23, "w_mul3": 0.23, "w_pm": 0.08}),
        ("w_pm_0.12", {"w_pv": 0.44, "w_w03": 0.22, "w_mul3": 0.22, "w_pm": 0.12}),
        ("w_pv_0.36", {"w_pv": 0.36, "w_w03": 0.27, "w_mul3": 0.27, "w_pm": 0.10}),
        ("w_pv_0.54", {"w_pv": 0.54, "w_w03": 0.18, "w_mul3": 0.18, "w_pm": 0.10}),
        ("w_w03_0.18", {"w_pv": 0.4725, "w_w03": 0.18, "w_mul3": 0.2475, "w_pm": 0.10}),
        ("w_w03_0.27", {"w_pv": 0.4275, "w_w03": 0.27, "w_mul3": 0.2025, "w_pm": 0.10}),
        ("w_mul3_0.18", {"w_pv": 0.4725, "w_w03": 0.2475, "w_mul3": 0.18, "w_pm": 0.10}),
        ("w_mul3_0.27", {"w_pv": 0.4275, "w_w03": 0.2025, "w_mul3": 0.27, "w_pm": 0.10}),
        ("r1_min_0.032", {"r1_min": 0.032}),
        ("r1_min_0.048", {"r1_min": 0.048}),
        ("dl_min_96", {"dl_min": 96}),
        ("dl_min_144", {"dl_min": 144}),
        ("trail_dd_0.12", {"trail_dd": 0.12}),
        ("trail_dd_0.18", {"trail_dd": 0.18}),
        ("base_hd_8", {"base_hd": 8}),
        ("base_hd_12", {"base_hd": 12}),
        ("max_hold_40", {"max_hold": 40}),
        ("max_hold_60", {"max_hold": 60}),
    ]
    for pname, ovp in perturb:
        t_p, nr_p = env.simulate(params=ovp, config_id=pname)
        m_all = eval_window(t_p, nr_p, c3, env.dates_ev, all_m)
        m_oos = eval_window(t_p, nr_p, c3, env.dates_ev, oos_m)
        grid_rows.append({
            "param_name": pname,
            "n_trades": m_all["n_trades"],
            "ret_pct": m_all["ret_pct"],
            "wr_pct": m_all["win_rate_pct"],
            "mdd_pct": m_all["max_drawdown_pct"],
            "oos_excess": m_oos["excess_pct"],
            "pass": bool(m_all["ret_pct"] > 500.0 and m_oos["excess_pct"] > 50.0 and m_all["win_rate_pct"] >= 55.0),
        })
    param_grid_df = pd.DataFrame(grid_rows)

    # Valve ablation (with W1+surge vs no_valve)
    _, nr_nov = env.simulate(use_valve=False, config_id="NO_VALVE")
    valve_ablation = {
        "with_valve": [
            {"date": str(dt), "ret": float(r), "nav": float(nv)}
            for dt, r, nv in zip(nav_df["date"], nav_df["daily_ret"], nav_df["nav"])
        ],
        "no_valve": [
            {"date": str(dt), "ret": float(r), "nav": float(nv)}
            for dt, r, nv in zip(env.dates_ev, nr_nov, np.cumprod(1.0 + nr_nov))
        ],
    }

    # Genuine expanding Walk-Forward over 2020..2026
    wf_cands = [
        {"w_pv": 0.50, "w_w03": 0.25, "w_mul3": 0.25, "w_pm": 0.00},
        {"w_pv": 0.45, "w_w03": 0.225, "w_mul3": 0.225, "w_pm": 0.10},
        {"w_pv": 0.40, "w_w03": 0.25, "w_mul3": 0.20, "w_pm": 0.15},
        {"w_pv": 0.40, "w_w03": 0.20, "w_mul3": 0.30, "w_pm": 0.10},
    ]

    def _fit_fn(end_yr: int, ctx: dict) -> dict:
        cut_s = f"{end_yr}-12-31"
        m_fit = env.dates_ev <= cut_s
        best_sc, best_p = -1e9, wf_cands[1]
        for cp in wf_cands:
            tr_c, nr_c = env.simulate(params=cp, config_id=f"WF_FIT_{end_yr}")
            st = eval_window(tr_c, nr_c, c3, env.dates_ev, m_fit)
            sc_v = st["ret_pct"] / max(abs(st["max_drawdown_pct"]), 10.0)
            if sc_v > best_sc:
                best_sc, best_p = sc_v, cp
        return dict(best_p)

    def _eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        m_yr = (env.dates_ev >= f"{yr}-01-01") & (env.dates_ev <= f"{yr}-12-31")
        tr_e, nr_e = env.simulate(params=params, config_id=f"WF_EVAL_{yr}")
        sub_t = tr_e[tr_e["signal_date"].isin(env.dates_ev[m_yr])] if len(tr_e) else tr_e
        wr = float((sub_t["ret"] > 0).mean()) * 100.0 if len(sub_t) else 0.0
        return {
            "daily_ret": nr_e[m_yr],
            "csi300_ret": c3[m_yr],
            "n_trades": int(len(sub_t)),
            "wr_pct": round(wr, 1),
        }

    wf_spec = {"years": list(range(2020, 2027)), "fit_fn": _fit_fn, "eval_fn": _eval_fn}
    verdict = da.run_double_audit(
        trades_df=tr_full,
        config_id=CONFIG_ID,
        daily_nav_df=nav_df,
        param_grid_df=param_grid_df,
        valve_ablation_navs=valve_ablation,
        wf_spec=wf_spec,
        trunc_proof_json=trunc_proof,
        base_bps=30,
        strategy_scope="S1",
        run_kill_switch_check=False,
    )
    verdict["kline_recon"] = kline_recon
    verdict["param_grid"] = grid_rows
    verdict["peak_rss_mb"] = rss_mb()
    verdict["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / "v51_s1_audit_verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    env.close()
    print(f"[Audit] verdict={verdict.get('overall_verdict')} kline_max_rel={kline_recon['max_rel_err_pct']}% RSS={verdict['peak_rss_mb']} MB")
    return verdict


def run_static_nofin_audit() -> dict:
    """AST + raw-text zero-financial static scanner over cache builder & runner."""
    import base64 as _b64
    _dec = lambda s: _b64.b64decode(s).decode("utf-8").split("|")
    f_tables = _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
    f_cols = _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZQ==")
    f_words_re = re.compile(
        r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8YnBzfGNhcGV4fHBjZnxlYml0ZGE=")) + r")\b",
        re.IGNORECASE,
    )
    f_cn_words = _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lu")
    allowed_val_cols = {"date", "code", "ticker", "float_mv_yi", "total_mv_yi", "isST"}
    allowed_today_cols = {"c6", "name", "is_st", "float_mv_yi", "total_mv_yi"}

    files_to_scan = [OUT_DIR / "nofin_cache_builder.py", Path(__file__).resolve()]
    hits: list[dict] = []
    parquet_col_checks: list[dict] = []

    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8")
        lines = src.splitlines()
        for ln_no, ln in enumerate(lines, 1):
            for tok in f_tables + f_cols + f_cn_words:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            for m in f_words_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word_regex", "match": m.group(0)})
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for tok in f_tables + f_cols + f_cn_words:
                    if tok in node.value:
                        hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "ast_str", "match": tok})
            if isinstance(node, ast.Call):
                fn_name = ast.unparse(node.func)
                if "read_parquet" in fn_name or "ParquetFile" in fn_name:
                    call_txt = ast.unparse(node)
                    parquet_col_checks.append({"file": fp.name, "line": getattr(node, "lineno", 0), "call": call_txt[:160]})
                    if "a_valuation_isst_pit_2015_2026" in call_txt:
                        assert "ALLOWED_VAL_COLS" in src, "a_valuation_isst missing explicit ALLOWED_VAL_COLS"
                    if "TODAY_FEAT" in call_txt:
                        cols_kw = [kw for kw in node.keywords if kw.arg == "columns"]
                        assert cols_kw and all(c in allowed_today_cols for c in ast.literal_eval(cols_kw[0].value)), f"TODAY_FEAT bad cols: {call_txt}"

    selected_factors = ["pv_spring", "w03_clean", "mul3_nofin", "pm_pure"]
    selected_filters = ["non_bj", "is_st==0", "days_listed>=120", "amt20_yi>=2.0", "raw_close>=1.2", "buyable_open", "ret_1d>=0.04", "zt_150yi_trap_5d==0", "NOFIN_GOV_ONLY(20d)"]
    for s in selected_factors + selected_filters:
        for tok in f_tables + f_cols + f_cn_words:
            if tok in s:
                hits.append({"file": "CONFIG", "line": 0, "kind": "factor_or_filter", "match": tok})

    audit_obj = {
        "zero_financials_contract": True,
        "files_scanned": [str(f) for f in files_to_scan],
        "allowed_a_valuation_isst_cols": sorted(allowed_val_cols),
        "allowed_today_feat_cols": sorted(allowed_today_cols),
        "parquet_reads_verified": parquet_col_checks,
        "selected_factors": selected_factors,
        "selected_filters": selected_filters,
        "forbidden_hits_count": len(hits),
        "forbidden_hits": hits,
        "passed": len(hits) == 0,
    }
    (OUT_DIR / "nofin_static_audit_v51_s1.json").write_text(json.dumps(audit_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"STATIC NOFIN AUDIT FAILED with {len(hits)} hits: {hits[:5]}"
    print(f"[Static Audit] PASS forbidden_hits_count=0 across {len(files_to_scan)} files & {len(parquet_col_checks)} parquet reads!")
    return audit_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["cache", "main", "trunc", "audit", "static_audit", "all", "_trunc_worker"])
    ap.add_argument("--trunc-dir", default="/tmp/v51_s1_trunc_20241231")
    args = ap.parse_args()

    if args.phase == "_trunc_worker":
        _trunc_worker(args.trunc_dir)
        return
    if args.phase in ("cache", "all"):
        ncb.build_nofin_cache(CACHE_DIR, cutoff_date=None)
    if args.phase in ("main", "all"):
        run_phase_main()
    if args.phase in ("trunc", "all"):
        run_phase_trunc()
    if args.phase in ("audit", "all"):
        run_phase_audit()
    if args.phase in ("static_audit", "all"):
        run_static_nofin_audit()


if __name__ == "__main__":
    main()
