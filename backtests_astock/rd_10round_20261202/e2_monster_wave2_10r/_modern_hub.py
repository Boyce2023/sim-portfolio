#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_modern_hub.py — Strictly PIT Modern-Era (2020-08-24..2026-12-01, warmup from 2019-06-01)
Data Hub for Engine 2 Track-2 10-Round Marathon.
Zero yfinance (D12). Read-only on all SQLite (?mode=ro) and parquet sources.
Caches strictly inside _cache/ under e2_monster_wave2_10r/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import pickle
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
WORK_DIR = SIM / "backtests_astock/rd_10round_20261202/e2_monster_wave2_10r"
CACHE_DIR = WORK_DIR / "_cache"

AD_PARQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"
ST_UNIV_JSON = DATA / "st_universe.json"
DMP_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
W2B_DIR = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"

THS_YOUZI_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/ths_pit_youzi_5y.parquet"
CLEAN_LHB_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/clean_lhb_5y.parquet"
FLASH_HEAT_PARQ = DATA / "pit_flash_ir_industry_heat_2021_2026.parquet"
ZT_TAPE_DB = DATA / "zt_micro_tape_5y_pit.db"
NAMES_MAP_JSON = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache/stock_names_map.json"
FUND_PARQ = DATA / "a_fundamentals_pit_2015_2026.parquet"
IND_CSV = DATA / "industry.csv"
HOLDERS_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_FREE_JSON = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"

WARMUP_START = "2019-06-01"
MODERN_START = "2020-08-24"
MODERN_END = "2026-12-01"

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规)"
)
REG_INC = ("监管函", "关注函", "通报批评", "公开谴责", "立案")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")
KPL_META_EXCLUDE = {"其他", "新股与次新股", "次新股", "ST板块", "公告", "复牌", ""}

RE_LHASA = re.compile(r"(?:拉萨|东方财富证券.*拉萨)")
RE_INST = re.compile(r"机构专用")
RE_QUANT = re.compile(
    r"(?:华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰(?:君安|海通).*总部|摩根大通|量化)"
)
RE_FAMOUS_YOUZI = re.compile(
    r"(?:章盟主|方新侠|作手新一|炒股养家|宁波桑田路|赵老哥|欢乐海岸|宁波和源路|上海溧阳路|杭州帮|古北路|交易猿|佛山|益田路|成都|上塘路|新生代|呼家楼|六一中路|消闲派)"
)
LHB_CAT_EXPLAIN_RE = re.compile(r"(?:10个交易日|30个交易日|严重异常)")
LHB_CAT_NAMES = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "机构", "沪股通", "投资者分类"}


def classify_board_id(ticker: str) -> int:
    c = ticker[:6]
    if c.startswith(("688", "689")):
        return 3
    if c.startswith(("300", "301")):
        return 2
    if c.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "004", "302")):
        return 1
    return 0


def round2_arr(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


def rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).max().to_numpy(dtype=np.float32)


def rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).min().to_numpy(dtype=np.float32)


def rolling_mean(arr: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).mean().to_numpy(dtype=np.float32)


def compute_streaks(is_zt: np.ndarray, is_ow_zt: np.ndarray, has_trade: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T, N = is_zt.shape
    zt_streak = np.zeros((T, N), dtype=np.int16)
    turn_zt_streak = np.zeros((T, N), dtype=np.int16)
    streak_start = np.full((T, N), -1, dtype=np.int32)
    prev_s = np.zeros(N, dtype=np.int16)
    prev_tz = np.zeros(N, dtype=np.int16)
    prev_st = np.full(N, -1, dtype=np.int32)
    for t in range(T):
        z, ht = is_zt[t], has_trade[t]
        tz = z & (~is_ow_zt[t])
        cont = z & ht
        cur_s = np.where(cont, prev_s + 1, 0).astype(np.int16)
        cur_tz = np.where(cont, prev_tz + tz.astype(np.int16), 0).astype(np.int16)
        cur_st = np.where(cont, np.where(prev_s > 0, prev_st, t), -1).astype(np.int32)
        zt_streak[t], turn_zt_streak[t], streak_start[t] = cur_s, cur_tz, cur_st
        prev_s, prev_tz, prev_st = cur_s, cur_tz, cur_st
    return zt_streak, turn_zt_streak, streak_start


def load_stock_names(codes: np.ndarray) -> dict[str, str]:
    cset = set(str(c) for c in codes)
    names: dict[str, str] = {}
    if NAMES_MAP_JSON.exists():
        snm = json.loads(NAMES_MAP_JSON.read_text(encoding="utf-8"))
        for k, v in snm.items():
            c6 = str(k)[:6].zfill(6)
            if c6 in cset and v:
                names[c6] = str(v).strip()
    if len(names) < len(cset) and FUND_PARQ.exists():
        f = pd.read_parquet(FUND_PARQ, columns=["SECURITY_CODE", "SECURITY_NAME_ABBR"]).dropna().drop_duplicates("SECURITY_CODE", keep="last")
        for r in f.itertuples(index=False):
            c6 = str(r.SECURITY_CODE).zfill(6)
            if c6 in cset and c6 not in names:
                names[c6] = str(r.SECURITY_NAME_ABBR).strip()
    if len(names) < len(cset) and IND_CSV.exists():
        ind = pd.read_csv(IND_CSV, usecols=["code", "code_name"]).dropna()
        for r in ind.itertuples(index=False):
            c6 = str(r.code)[-6:].zfill(6)
            if c6 in cset and c6 not in names:
                names[c6] = str(r.code_name).strip()
    if len(names) < len(cset) and ZT_TAPE_DB.exists():
        con = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
        for sc, sn in con.execute("SELECT DISTINCT sec_code, sec_name FROM zt_micro_tape"):
            c6 = str(sc).zfill(6)
            if c6 in cset and c6 not in names and sn:
                names[c6] = str(sn).strip()
        con.close()
    if len(names) < len(cset) and THS_YOUZI_PARQ.exists():
        ths = pd.read_parquet(THS_YOUZI_PARQ, columns=["stock_code", "stock_name"]).dropna().drop_duplicates("stock_code", keep="last")
        for r in ths.itertuples(index=False):
            c6 = str(r.stock_code).zfill(6)
            if c6 in cset and c6 not in names:
                names[c6] = str(r.stock_name).strip()
    return names


def build_sw2_panel(d: dict[str, Any]) -> dict[str, np.ndarray]:
    T, N = d["T"], d["N"]
    sw2, sw2_names = d["sw2"], d["sw2_names"]
    S, unk2 = len(sw2_names), int(d["unk2"])
    non_st = d["has_trade"] & (~d["is_st"]) & (d["days_listed"] >= 6) & np.isfinite(d["ret1"])
    ret1 = np.where(non_st, d["ret1"], 0.0)
    is_zt = d["is_zt"] & non_st
    is_strong = non_st & (d["ret1"] >= 0.05)
    is_lb2 = non_st & (d["zt_streak"] >= 2)

    sw2_n = np.zeros((T, S), dtype=np.int32)
    sw2_zt = np.zeros((T, S), dtype=np.int32)
    sw2_strong = np.zeros((T, S), dtype=np.int32)
    sw2_lb2 = np.zeros((T, S), dtype=np.int32)
    sw2_ew = np.zeros((T, S), dtype=np.float32)

    for s in range(S):
        if s == unk2:
            continue
        m = non_st & (sw2 == s)
        cnt = np.sum(m, axis=1)
        sw2_n[:, s] = cnt
        sw2_zt[:, s] = np.sum(is_zt & (sw2 == s), axis=1)
        sw2_strong[:, s] = np.sum(is_strong & (sw2 == s), axis=1)
        sw2_lb2[:, s] = np.sum(is_lb2 & (sw2 == s), axis=1)
        sum_r = np.sum(np.where(m, ret1, 0.0), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sw2_ew[:, s] = np.where(cnt > 0, sum_r / np.maximum(cnt, 1), 0.0)

    sw2_idx = np.cumprod(1.0 + sw2_ew.astype(np.float64), axis=0)
    def pct_chg(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float32)
        out[k:] = (arr[k:] / np.maximum(arr[:-k], 1e-6) - 1.0).astype(np.float32)
        return out

    sw2_r3, sw2_r5, sw2_r10 = pct_chg(sw2_idx, 3), pct_chg(sw2_idx, 5), pct_chg(sw2_idx, 10)
    sw2_zt3 = pd.DataFrame(sw2_zt).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    sw2_zt5 = pd.DataFrame(sw2_zt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    sw2_zt10 = pd.DataFrame(sw2_zt).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)

    csi_c = d["csi300_c"]
    csi_r3 = np.zeros(T, dtype=np.float32); csi_r3[3:] = (csi_c[3:] / np.maximum(csi_c[:-3], 1e-6) - 1.0).astype(np.float32)
    csi_r5 = np.zeros(T, dtype=np.float32); csi_r5[5:] = (csi_c[5:] / np.maximum(csi_c[:-5], 1e-6) - 1.0).astype(np.float32)
    csi_r10 = np.zeros(T, dtype=np.float32); csi_r10[10:] = (csi_c[10:] / np.maximum(csi_c[:-10], 1e-6) - 1.0).astype(np.float32)

    sw2_ex3 = sw2_r3 - csi_r3[:, None]
    sw2_ex5 = sw2_r5 - csi_r5[:, None]
    sw2_ex10 = sw2_r10 - csi_r10[:, None]

    valid_s = np.ones(S, dtype=bool)
    if 0 <= unk2 < S:
        valid_s[unk2] = False
    sw2_rank_r5 = np.full((T, S), 999, dtype=np.int16)
    sw2_rank_r10 = np.full((T, S), 999, dtype=np.int16)
    sw2_rank_zt5 = np.full((T, S), 999, dtype=np.int16)
    for t in range(T):
        idx_s = np.flatnonzero(valid_s & (sw2_n[t] >= 3))
        if len(idx_s) == 0:
            continue
        sw2_rank_r5[t, idx_s[np.argsort(-sw2_r5[t, idx_s], kind="mergesort")]] = np.arange(1, len(idx_s) + 1, dtype=np.int16)
        sw2_rank_r10[t, idx_s[np.argsort(-sw2_r10[t, idx_s], kind="mergesort")]] = np.arange(1, len(idx_s) + 1, dtype=np.int16)
        sw2_rank_zt5[t, idx_s[np.argsort(-(sw2_zt5[t, idx_s] + 1e-3 * sw2_r5[t, idx_s]), kind="mergesort")]] = np.arange(1, len(idx_s) + 1, dtype=np.int16)

    return {
        "sw2_n": sw2_n, "sw2_zt": sw2_zt, "sw2_strong": sw2_strong, "sw2_lb2": sw2_lb2,
        "sw2_ew": sw2_ew, "sw2_r3": sw2_r3, "sw2_r5": sw2_r5, "sw2_r10": sw2_r10,
        "sw2_ex3": sw2_ex3, "sw2_ex5": sw2_ex5, "sw2_ex10": sw2_ex10,
        "sw2_zt3": sw2_zt3, "sw2_zt5": sw2_zt5, "sw2_zt10": sw2_zt10,
        "sw2_rank_r5": sw2_rank_r5, "sw2_rank_r10": sw2_rank_r10, "sw2_rank_zt5": sw2_rank_zt5,
    }


def build_flash_heat_sw2_arrays(d: dict[str, Any]) -> dict[str, np.ndarray]:
    T, d2i = d["T"], d["d2i"]
    sw2_names = list(d["sw2_names"])
    S = len(sw2_names)
    s2idx = {str(nm): i for i, nm in enumerate(sw2_names)}
    cols_want = [
        "trade_date", "theme_layer", "theme_name",
        "flash_share_5d_t1", "heat_z_60d_t1", "mainline_20d_z120_t1",
        "surge_ratio_5d_vs_60d_t1", "top3_streak_days_t1", "top3_streak_20d_t1",
        "ir_surge_z_60d_t1", "flash_x_ir_resonance_t1", "inst_ind_lead_z_t1",
        "retail_lag_z_t1", "inst_lead_minus_retail_lag_t1", "broker_report_share_z_60d_t1",
    ]
    fh = pd.read_parquet(FLASH_HEAT_PARQ, columns=cols_want)
    fh = fh[fh["theme_layer"] == "SW2"].copy()
    fh["ti"] = fh["trade_date"].astype(str).str[:10].map(d2i)
    fh["si"] = fh["theme_name"].astype(str).map(s2idx)
    fh = fh.dropna(subset=["ti", "si"])
    ti = fh["ti"].to_numpy(dtype=np.int32)
    si = fh["si"].to_numpy(dtype=np.int32)
    out = {}
    for c in cols_want[3:]:
        m = np.full((T, S), np.nan, dtype=np.float32)
        m[ti, si] = fh[c].to_numpy(dtype=np.float32)
        out[c] = m
    return out


def build_aux_maps(d: dict[str, Any]) -> dict[str, Any]:
    d2i, c2j = d["d2i"], d["c2j"]

    ths = pd.read_parquet(
        THS_YOUZI_PARQ,
        columns=["date", "stock_code", "is_three", "all_inflow", "cap_inflow", "cap_count", "org_inflow", "org_count", "capital_icons_str"],
    )
    ths = ths.sort_values(["date", "stock_code", "is_three"], ascending=[True, True, True]).drop_duplicates(["date", "stock_code"], keep="first")
    ths_map: dict[tuple[int, int], tuple[float, float, int, float, int, int, int]] = {}
    for r in ths.itertuples(index=False):
        ti = d2i.get(str(r.date)[:10])
        j = c2j.get(str(r.stock_code).zfill(6))
        if ti is None or j is None:
            continue
        icons = str(r.capital_icons_str or "")
        has_fam = 1 if RE_FAMOUS_YOUZI.search(icons) else 0
        has_q = 1 if "量化" in icons else 0
        all_in = 0.0 if pd.isna(r.all_inflow) else float(r.all_inflow) / 1e4
        cap_in = 0.0 if pd.isna(r.cap_inflow) else float(r.cap_inflow) / 1e4
        org_in = 0.0 if pd.isna(r.org_inflow) else float(r.org_inflow) / 1e4
        ths_map[(int(ti), int(j))] = (all_in, cap_in, int(r.cap_count or 0), org_in, int(r.org_count or 0), has_fam, has_q)

    lhb = pd.read_parquet(
        CLEAN_LHB_PARQ,
        columns=["date", "stock_code", "is_three", "TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "side"],
    )
    lhb["ti"] = lhb["date"].astype(str).str[:10].map(d2i)
    lhb["j"] = lhb["stock_code"].astype(str).str.zfill(6).map(c2j)
    lhb = lhb.dropna(subset=["ti", "j"]).copy()
    lhb["ti"] = lhb["ti"].astype(np.int32)
    lhb["j"] = lhb["j"].astype(np.int32)
    lhb = lhb[~lhb["OPERATEDEPT_NAME"].astype(str).isin(LHB_CAT_NAMES)]
    lhb = lhb[~lhb["EXPLANATION"].astype(str).str.contains(LHB_CAT_EXPLAIN_RE, na=False)]
    lhb["vol_tot"] = lhb["BUY"].fillna(0.0) + lhb["SELL"].fillna(0.0)
    tid_vol = lhb.groupby(["ti", "j", "is_three", "TRADE_ID"], as_index=False)["vol_tot"].sum()
    tid_vol = tid_vol.sort_values(["ti", "j", "is_three", "vol_tot"], ascending=[True, True, True, False]).drop_duplicates(["ti", "j"], keep="first")
    lhb = lhb.merge(tid_vol[["ti", "j", "TRADE_ID"]], on=["ti", "j", "TRADE_ID"], how="inner")

    dept_s = lhb["OPERATEDEPT_NAME"].astype(str)
    lhb["is_lhasa"] = dept_s.str.contains(RE_LHASA, na=False)
    lhb["is_inst"] = dept_s.str.contains(RE_INST, na=False)
    lhb["is_quant"] = dept_s.str.contains(RE_QUANT, na=False)
    lhb["buy_v"] = lhb["BUY"].fillna(0.0)
    lhb["sell_v"] = lhb["SELL"].fillna(0.0)
    lhb["net_v"] = lhb["NET"].fillna(lhb["buy_v"] - lhb["sell_v"])

    lhb_map: dict[tuple[int, int], tuple[float, float, float, float, float, float, float]] = {}
    for (ti_v, j_v), grp in lhb.groupby(["ti", "j"], sort=False):
        b_rows = grp[grp["side"] == "B"]
        s_rows = grp[grp["side"] == "S"]
        tot_b = float(b_rows["buy_v"].sum())
        tot_s = float(s_rows["sell_v"].sum())
        lh_b = float(b_rows.loc[b_rows["is_lhasa"], "buy_v"].sum())
        lh_pct = lh_b / tot_b if tot_b > 0 else 0.0
        b_shares = b_rows["buy_v"].to_numpy(float) / tot_b if tot_b > 0 else np.zeros(0)
        b_top1 = float(np.max(b_shares)) if len(b_shares) > 0 else 0.0
        b_hhi = float(np.sum(b_shares ** 2)) if len(b_shares) > 0 else 0.0
        inst_net = float(grp.loc[grp["is_inst"], "net_v"].sum()) / 1e4
        quant_net = float(grp.loc[grp["is_quant"], "net_v"].sum()) / 1e4
        tot_net = float(grp["net_v"].sum()) / 1e4
        lhb_map[(int(ti_v), int(j_v))] = (lh_pct, b_top1, b_hhi, inst_net, tot_net, quant_net, (tot_b - tot_s) / 1e4)

    zt_tape: dict[tuple[int, int], tuple[float, float, int, int, str]] = {}
    con = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    for td, sc, fst, sa, obc, bc, pn in con.execute(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count, board_count, plate_name FROM zt_micro_tape"
    ):
        ti_v = d2i.get(str(td)[:10])
        j_v = c2j.get(str(sc).zfill(6))
        if ti_v is None or j_v is None:
            continue
        mins = np.nan
        if fst and len(fst) >= 5:
            try:
                hh, mm = int(fst[:2]), int(fst[3:5])
                m0 = hh * 60 + mm
                mins = max(0.0, m0 - 570.0) if m0 <= 690 else (120.0 if m0 < 780 else 120.0 + min(120.0, m0 - 780.0))
            except Exception:
                pass
        zt_tape[(int(ti_v), int(j_v))] = (float(mins), float(sa or 0.0) / 1e8, int(obc or 0), int(bc or 1), str(pn or ""))
    con.close()

    holders: dict[str, list[tuple[str, str, float]]] = {}
    if HOLDERS_JSON.exists():
        raw_h = json.loads(HOLDERS_JSON.read_text(encoding="utf-8"))
        for c6, lst in raw_h.items():
            c6z = str(c6).zfill(6)
            if lst:
                sr = sorted(
                    [(str(x[0])[:10], str(x[1])[:10], float(x[2])) for x in lst if len(x) >= 3 and str(x[0])[:10] >= "2000-01-01"],
                    key=lambda x: (x[0], x[1]),
                )
                if sr:
                    holders[c6z] = sr
    if HOLDERS_FREE_JSON.exists():
        raw_f = json.loads(HOLDERS_FREE_JSON.read_text(encoding="utf-8"))
        for c6, lst in raw_f.items():
            c6z = str(c6).zfill(6)
            if c6z not in holders and lst:
                by_ed = {}
                for it in lst:
                    nd = str(it.get("NOTICE_DATE") or "")[:10]
                    ed = str(it.get("END_DATE") or "")[:10]
                    rt = float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                    if nd >= "2000-01-01" and ed and rt > 0:
                        rec = by_ed.setdefault(ed, [nd, 0.0])
                        rec[0] = min(rec[0], nd)
                        rec[1] += rt
                if by_ed:
                    holders[c6z] = sorted([(v[0], ed, min(95.0, v[1])) for ed, v in by_ed.items()])

    return {"ths_map": ths_map, "lhb_map": lhb_map, "zt_tape": zt_tape, "holders": holders}


def load_modern_hub(use_cache: bool = True) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "modern_hub.pkl"
    if use_cache and cache_path.exists():
        t0 = time.time()
        with open(cache_path, "rb") as f:
            hub = pickle.load(f)
        print(f"[ModernHub Hit] Loaded {cache_path.name} in {time.time()-t0:.2f}s (T={hub['d']['T']}, N={hub['d']['N']}).")
        return hub

    t0 = time.time()
    print(f"[ModernHub 1/5] Loading daily + delisted parquet (days_listed exact, slice {WARMUP_START}..2026-12-02)...")
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    ad = pd.read_parquet(AD_PARQ, columns=cols)
    dl = pd.read_parquet(DELIST_PARQ, columns=cols)
    full = pd.concat([ad, dl], ignore_index=True)
    del ad, dl
    full["board_id"] = [classify_board_id(t) for t in full["ticker"].to_numpy()]
    full = full[full["board_id"] > 0].copy()
    full = full.sort_values(["ticker", "date"], kind="mergesort").drop_duplicates(["ticker", "date"], keep="first").reset_index(drop=True)
    full["days_listed"] = full.groupby("ticker").cumcount() + 1

    sub = full[(full["date"] >= pd.Timestamp(WARMUP_START)) & (full["date"] <= pd.Timestamp("2026-12-02"))].copy()
    sub["date_s"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
    del full

    na_q = sub["qfq_factor"].isna() | (sub["qfq_factor"] <= 0)
    if na_q.any():
        sub.loc[na_q, "qfq_factor"] = 1.0
        sub.loc[na_q, "adj_close"] = sub.loc[na_q, "close"]

    dates = np.array(sorted(sub["date_s"].unique()), dtype=str)
    tickers = np.array(sorted(sub["ticker"].unique()), dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype=str)
    T, N = len(dates), len(tickers)
    d2i = {str(x): i for i, x in enumerate(dates)}
    t2j = {str(x): j for j, x in enumerate(tickers)}
    c2j = {str(x): j for j, x in enumerate(codes)}
    board_id = np.array([classify_board_id(t) for t in tickers], dtype=np.int8)

    ti = sub["date_s"].map(d2i).to_numpy(dtype=np.int32)
    tj = sub["ticker"].map(t2j).to_numpy(dtype=np.int32)

    def make_mat(val: np.ndarray, dtype=np.float32, fill=np.nan) -> np.ndarray:
        m = np.full((T, N), fill, dtype=dtype)
        m[ti, tj] = val.astype(dtype, copy=False)
        return m

    open_raw = make_mat(sub["open"].to_numpy())
    high_raw = make_mat(sub["high"].to_numpy())
    low_raw = make_mat(sub["low"].to_numpy())
    close_raw = make_mat(sub["close"].to_numpy())
    adj_close = make_mat(sub["adj_close"].to_numpy())
    qfq = make_mat(sub["qfq_factor"].to_numpy())
    vol = make_mat(sub["volume"].to_numpy(), fill=0.0)
    amt = make_mat(sub["amount"].to_numpy(), fill=0.0)
    oshare = make_mat(sub["oshare"].to_numpy())
    turn = make_mat(sub["turn"].to_numpy(), fill=np.nan)
    days_listed = make_mat(sub["days_listed"].to_numpy(), dtype=np.int32, fill=0)
    del sub

    has_trade = np.isfinite(close_raw) & (close_raw > 0) & (vol > 0) & np.isfinite(open_raw) & (open_raw > 0)
    adj_open = np.where(has_trade & (qfq > 0), open_raw / qfq, np.nan).astype(np.float32)
    adj_high = np.where(has_trade & (qfq > 0), high_raw / qfq, np.nan).astype(np.float32)
    adj_low = np.where(has_trade & (qfq > 0), low_raw / qfq, np.nan).astype(np.float32)
    adj_close_ff = pd.DataFrame(adj_close).ffill().to_numpy(dtype=np.float32)
    prev_adj_c = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_close_ff[:-1]])
    ref_prev_c = prev_adj_c * qfq

    print(f"[ModernHub 2/5] Matrix ({T}x{N}). Loading PIT isST & float_mv...")
    val = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "isST", "float_mv_yi"])
    val = val[(val["date"] >= "2019-01-01") & val["ticker"].isin(t2j)].copy()
    v_ti = val["date"].map(d2i).to_numpy()
    v_tj = val["ticker"].map(t2j).to_numpy()
    ok_v = pd.notna(v_ti) & pd.notna(v_tj)
    v_ti, v_tj = v_ti[ok_v].astype(np.int32), v_tj[ok_v].astype(np.int32)

    is_st = np.full((T, N), np.nan, dtype=np.float32)
    is_st[v_ti, v_tj] = val.loc[ok_v, "isST"].to_numpy(dtype=np.float32)
    is_st_bool = (pd.DataFrame(is_st).ffill().fillna(0.0).to_numpy() > 0.5)

    st_json = json.load(open(ST_UNIV_JSON, encoding="utf-8"))
    st_codes = {str(x)[-6:].zfill(6) for x in (st_json.get("codes", st_json) if isinstance(st_json, dict) else st_json)}
    st_mask_j = np.array([c in st_codes for c in codes], dtype=bool)
    post_val = dates > "2026-11-26"
    if post_val.any():
        is_st_bool[post_val, :] |= st_mask_j[None, :]

    float_mv = np.full((T, N), np.nan, dtype=np.float32)
    float_mv[v_ti, v_tj] = val.loc[ok_v, "float_mv_yi"].to_numpy(dtype=np.float32)
    est_fmv = close_raw * oshare / 1e8
    float_mv = np.where(np.isfinite(float_mv) & (float_mv > 0), float_mv, est_fmv).astype(np.float32)
    del val

    with np.errstate(divide="ignore", invalid="ignore"):
        est_turn = np.where(has_trade & (oshare > 0), vol / oshare * 100.0, np.nan)
    turn_pct = np.where(np.isfinite(turn) & (turn > 0), np.where(turn < 1.0, turn * 100.0, turn), est_turn).astype(np.float32)

    is_20_mat = (board_id[None, :] == 3) | ((board_id[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    st_lim = np.where((~is_20_mat) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10))
    eff_lim = np.where(is_st_bool, st_lim, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)

    zt_px = round2_arr(ref_prev_c * (1.0 + eff_lim))
    dt_px = round2_arr(ref_prev_c * (1.0 - eff_lim))
    is_zt = has_trade & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    touched_zt = has_trade & np.isfinite(zt_px) & (high_raw >= zt_px - 0.005)
    is_dt = has_trade & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    is_one_word = has_trade & (np.abs(high_raw - low_raw) <= 0.005)
    is_one_word_zt = is_zt & is_one_word

    ret1 = np.where(has_trade & (prev_adj_c > 0), adj_close / prev_adj_c - 1.0, np.nan).astype(np.float32)
    open_gap = np.where(has_trade & (prev_adj_c > 0), adj_open / prev_adj_c - 1.0, np.nan).astype(np.float32)

    print("[ModernHub 3/5] Computing streaks, MAs, indices, hr10/hr30, SW2, KPL...")
    zt_streak, turn_zt_streak, streak_start = compute_streaks(is_zt, is_one_word_zt, has_trade)
    ma5 = rolling_mean(adj_close_ff, 5, 3)
    ma10 = rolling_mean(adj_close_ff, 10, 5)
    ma20 = rolling_mean(adj_close_ff, 20, 10)
    hi20 = rolling_max(np.where(has_trade, adj_high, np.nan), 20)
    lo20 = rolling_min(np.where(has_trade, adj_low, np.nan), 20)
    pos20 = np.where(hi20 > lo20, (adj_close_ff - lo20) / (hi20 - lo20), 0.5).astype(np.float32)
    hi60 = rolling_max(np.where(has_trade, adj_high, np.nan), 60)
    lo60 = rolling_min(np.where(has_trade, adj_low, np.nan), 60)
    pos60 = np.where(hi60 > lo60, (adj_close_ff - lo60) / (hi60 - lo60), 0.5).astype(np.float32)
    r20 = adj_close_ff / np.vstack([np.full((20, N), np.nan, dtype=np.float32), adj_close_ff[:-20]]) - 1.0

    rng_t = np.maximum(high_raw - low_raw, 1e-6)
    clv = np.where(has_trade, (close_raw - low_raw) / rng_t, 0.5).astype(np.float32)
    upper_shadow = np.where(has_trade, (high_raw - np.maximum(open_raw, close_raw)) / rng_t, 0.0).astype(np.float32)
    lower_shadow = np.where(has_trade, (np.minimum(open_raw, close_raw) - low_raw) / rng_t, 0.0).astype(np.float32)

    non_st_tr = has_trade & (~is_st_bool) & (days_listed >= 6) & np.isfinite(ret1)
    n_active = np.maximum(1, np.sum(non_st_tr, axis=1))
    mkt_ew_ret = np.sum(np.where(non_st_tr, ret1, 0.0), axis=1) / n_active
    mkt_up_ratio = np.sum(non_st_tr & (ret1 > 0), axis=1) / n_active
    mkt_zt10 = np.sum(is_zt & non_st_tr & (~is_20_mat), axis=1)
    mkt_zt20 = np.sum(is_zt & non_st_tr & is_20_mat, axis=1)
    mkt_zt_tot = mkt_zt10 + mkt_zt20
    mkt_dt10 = np.sum(is_dt & non_st_tr & (~is_20_mat), axis=1)
    mkt_dt20 = np.sum(is_dt & non_st_tr & is_20_mat, axis=1)
    mkt_dt_tot = mkt_dt10 + mkt_dt20
    mkt_zhaban = np.sum(touched_zt & (~is_zt) & non_st_tr, axis=1)
    mkt_touched_zt = np.sum(touched_zt & non_st_tr, axis=1)
    mkt_zhaban_rate = np.where(mkt_touched_zt > 0, mkt_zhaban / mkt_touched_zt, 0.0)
    mkt_max_streak = np.max(np.where(non_st_tr, zt_streak, 0), axis=1)
    mkt_amt_yi = np.nansum(np.where(has_trade, amt, 0.0), axis=1) / 1e8

    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "csi300_close", "sh_comp_close"])
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp.set_index("date").reindex(dates)
    idx_5y = json.load(open(IDX_5Y_JSON, encoding="utf-8"))
    csi300_c = np.array(dmp["csi300_close"].to_numpy(dtype=np.float64), copy=True)
    sh_a_c = np.array(dmp["sh_comp_close"].to_numpy(dtype=np.float64), copy=True)
    sz_a_c = np.array(dmp["csi300_close"].to_numpy(dtype=np.float64), copy=True)
    for ti_d, ds_str in enumerate(dates):
        if ds_str in idx_5y.get("sh000300", {}):
            csi300_c[ti_d] = float(idx_5y["sh000300"][ds_str])
        if ds_str in idx_5y.get("sh000002", {}):
            sh_a_c[ti_d] = float(idx_5y["sh000002"][ds_str])
        if ds_str in idx_5y.get("sz399107", {}):
            sz_a_c[ti_d] = float(idx_5y["sz399107"][ds_str])
    csi300_c = pd.Series(csi300_c).ffill().bfill().to_numpy(dtype=np.float64)
    sh_a_c = pd.Series(sh_a_c).ffill().bfill().to_numpy(dtype=np.float64)
    sz_a_c = pd.Series(sz_a_c).ffill().bfill().to_numpy(dtype=np.float64)
    csi300_r5 = (pd.Series(csi300_c) / pd.Series(csi300_c).shift(5) - 1.0).to_numpy(dtype=np.float64)
    csi300_r1 = (pd.Series(csi300_c) / pd.Series(csi300_c).shift(1) - 1.0).to_numpy(dtype=np.float64)

    is_sh = np.array([c.startswith("6") for c in codes], dtype=bool)
    hr10_pit = np.full((T, N), np.nan, dtype=np.float32)
    hr30_pit = np.full((T, N), np.nan, dtype=np.float32)
    for k in range(1, 11):
        c_k = np.vstack([np.full((k, N), np.nan, dtype=np.float32), adj_close_ff[:-k]])
        r_sh = np.concatenate([np.full(k, np.nan), sh_a_c[k:] / sh_a_c[:-k]])[:, None]
        r_sz = np.concatenate([np.full(k, np.nan), sz_a_c[k:] / sz_a_c[:-k]])[:, None]
        i_rat = np.where(is_sh[None, :], r_sh, r_sz)
        lim_px = c_k * (2.0 + (i_rat - 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            hr_k = lim_px / np.maximum(adj_close_ff, 1e-6) - 1.0
        hr10_pit = np.fmin(hr10_pit, hr_k.astype(np.float32))
    for k in range(1, 31):
        c_k = np.vstack([np.full((k, N), np.nan, dtype=np.float32), adj_close_ff[:-k]])
        r_sh = np.concatenate([np.full(k, np.nan), sh_a_c[k:] / sh_a_c[:-k]])[:, None]
        r_sz = np.concatenate([np.full(k, np.nan), sz_a_c[k:] / sz_a_c[:-k]])[:, None]
        i_rat = np.where(is_sh[None, :], r_sh, r_sz)
        lim_px = c_k * (3.0 + (i_rat - 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            hr_k = lim_px / np.maximum(adj_close_ff, 1e-6) - 1.0
        hr30_pit = np.fmin(hr30_pit, hr_k.astype(np.float32))

    # SW2
    w2b_dates = np.load(W2B_DIR / "dates.npy", allow_pickle=True).astype(str)
    w2b_tickers = np.load(W2B_DIR / "tickers.npy", allow_pickle=True).astype(str)
    w2b_sw2 = np.load(W2B_DIR / "sw_l2.npy")
    sw_vocab = json.load(open(W2B_DIR / "sw_vocab.json", encoding="utf-8"))
    sw2_names, unk2 = sw_vocab["sw2"], int(sw_vocab["unk2"])
    sw2 = np.full((T, N), unk2, dtype=np.int16)
    w_d_idx = np.array([d2i.get(str(x), -1) for x in w2b_dates], dtype=np.int32)
    w_t_idx = np.array([t2j.get(str(x), -1) for x in w2b_tickers], dtype=np.int32)
    valid_wd, valid_wt = w_d_idx >= 0, w_t_idx >= 0
    sw2[np.ix_(w_d_idx[valid_wd], w_t_idx[valid_wt])] = w2b_sw2[np.ix_(valid_wd, valid_wt)]
    last_w_ti = d2i.get("2026-11-26", T - 1)
    for ti_post in range(last_w_ti + 1, T):
        sw2[ti_post] = sw2[last_w_ti]

    # KPL plates
    kpl_by_date: dict[str, dict[str, Any]] = {}
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = str(o["date"])[:10]
            if dt_s < WARMUP_START:
                continue
            plates_raw = []
            rk = 0
            for pl in o.get("plates", []):
                pname = str(pl.get("plate", "")).strip()
                stks = pl.get("stocks", [])
                c_set = {str(s[0]).strip().zfill(6) for s in stks if s and s[0]}
                if not c_set or pname in KPL_META_EXCLUDE:
                    continue
                rk += 1
                plates_raw.append((pname, rk, len(c_set), c_set))
            plates_raw.sort(key=lambda x: (-x[2], x[1]))
            plates_ranked = {}
            c_plates_ranked = defaultdict(list)
            for idx_p, (pname, _, cnt, c_set) in enumerate(plates_raw, 1):
                plates_ranked[pname] = (idx_p, cnt, c_set)
                for c6 in c_set:
                    c_plates_ranked[c6].append((pname, idx_p, cnt))
            kpl_by_date[dt_s] = {"plates": plates_ranked, "code_plates": dict(c_plates_ranked)}

    print("[ModernHub 4/5] Loading CNINFO/RegTox notices (mode=ro)...")
    tox_tmp, reg_tmp = defaultdict(list), defaultdict(list)
    conn_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for c6, pub_cst, title in conn_cn.execute("SELECT sec_code, pub_datetime_cst, title FROM notices"):
        pub_s = str(pub_cst or "")[:19]
        if pub_s < "2019-01-01":
            continue
        ti_s = str(title or "")
        c6z = str(c6).zfill(6)
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in REG_INC) and not any(w in ti_s for w in REG_EXC):
            reg_tmp[c6z].append(pub_s)
    conn_cn.close()

    rtx = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    for r in rtx.itertuples(index=False):
        pub_s = str(r.pub_datetime_cst or "")[:19]
        if pub_s < "2019-01-01":
            continue
        c6z = str(r.sec_code).zfill(6)
        ti_s = str(r.title or "")
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in REG_INC) and not any(w in ti_s for w in REG_EXC):
            reg_tmp[c6z].append(pub_s)
    del rtx

    tox_dt_by_code = {c6: np.array(sorted(set(lst)), dtype=str) for c6, lst in tox_tmp.items()}
    reg_dt_by_code = {c6: np.array(sorted(set(lst)), dtype=str) for c6, lst in reg_tmp.items()}

    d = {
        "dates": dates, "tickers": tickers, "codes": codes,
        "T": T, "N": N, "d2i": d2i, "t2j": t2j, "c2j": c2j,
        "board_id": board_id, "is_20_mat": is_20_mat,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "adj_close_ff": adj_close_ff, "prev_adj_c": prev_adj_c, "ref_prev_c": ref_prev_c, "qfq": qfq,
        "vol": vol, "amt": amt, "turn_pct": turn_pct, "oshare": oshare, "days_listed": days_listed,
        "has_trade": has_trade, "is_st": is_st_bool, "float_mv": float_mv,
        "zt_px": zt_px, "dt_px": dt_px, "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word": is_one_word, "is_one_word_zt": is_one_word_zt,
        "ret1": ret1, "open_gap": open_gap,
        "zt_streak": zt_streak, "turn_zt_streak": turn_zt_streak, "streak_start": streak_start,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "pos20": pos20, "pos60": pos60, "r20": r20,
        "clv": clv, "upper_shadow": upper_shadow, "lower_shadow": lower_shadow,
        "hr10_pit": hr10_pit, "hr30_pit": hr30_pit,
        "sh_a_c": sh_a_c, "sz_a_c": sz_a_c,
        "mkt_ew_ret": mkt_ew_ret, "mkt_up_ratio": mkt_up_ratio,
        "mkt_zt10": mkt_zt10, "mkt_zt20": mkt_zt20, "mkt_zt_tot": mkt_zt_tot,
        "mkt_dt10": mkt_dt10, "mkt_dt20": mkt_dt20, "mkt_dt_tot": mkt_dt_tot,
        "mkt_zhaban_rate": mkt_zhaban_rate, "mkt_max_streak": mkt_max_streak, "mkt_amt_yi": mkt_amt_yi,
        "csi300_c": csi300_c, "csi300_r1": csi300_r1, "csi300_r5": csi300_r5,
        "sw2": sw2, "sw2_names": sw2_names, "unk2": unk2,
        "kpl_by_date": kpl_by_date,
        "tox_dt_by_code": tox_dt_by_code, "reg_dt_by_code": reg_dt_by_code,
    }

    print("[ModernHub 5/5] Computing amt_rank, SW2 panel, Flash heat, LHB, THS, Top10 holders...")
    amt_rank = np.full((T, N), 9999, dtype=np.int16)
    for t in range(T):
        idx = np.flatnonzero(has_trade[t] & (amt[t] > 0))
        if len(idx) > 0:
            order = idx[np.argsort(-amt[t, idx], kind="mergesort")]
            amt_rank[t, order] = np.arange(1, len(order) + 1, dtype=np.int16)

    amt_ma5 = pd.DataFrame(np.where(has_trade, amt, np.nan)).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)
    amt_ma20 = pd.DataFrame(np.where(has_trade, amt, np.nan)).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float32)
    vol_ma5 = pd.DataFrame(np.where(has_trade, vol, np.nan)).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)
    vol_ma20 = pd.DataFrame(np.where(has_trade, vol, np.nan)).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float32)

    stock_names = load_stock_names(codes)
    sw2_panel = build_sw2_panel(d)
    flash_sw2 = build_flash_heat_sw2_arrays(d)
    aux_maps = build_aux_maps(d)

    hub = {
        "d": d,
        "stock_names": stock_names,
        "amt_rank": amt_rank,
        "amt_ma5": amt_ma5,
        "amt_ma20": amt_ma20,
        "vol_ma5": vol_ma5,
        "vol_ma20": vol_ma20,
        "sw2_panel": sw2_panel,
        "flash_sw2": flash_sw2,
        "aux_maps": aux_maps,
    }
    with open(cache_path, "wb") as f:
        pickle.dump(hub, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[ModernHub Done] {T}x{N} ({dates[0]}..{dates[-1]}), eval {MODERN_START}..{MODERN_END} cached in {time.time()-t0:.1f}s.")
    return hub


if __name__ == "__main__":
    h = load_modern_hub(use_cache=False)
    print("Verify 2020-08-24 idx:", h["d"]["d2i"].get("2020-08-24"), "2026-12-01 idx:", h["d"]["d2i"].get("2026-12-01"))
