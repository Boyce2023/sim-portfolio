#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_data_hub.py — Strictly PIT 10Y + 5Y Auxiliary Data Hub for Engine 2 V2.
Zero yfinance (D12). Read-only on all upstream parquet/sqlite/pickle files.
Caches enriched data strictly inside _cold_cache/ under engine2_v2_true_monster_wave2.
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
V1_CACHE = SIM / "backtests_astock/rd_new_alpha_3engines_20261202/engine2_monster_n_wave2/_cold_cache/pit_10y_matrix.pkl"
WORK_DIR = SIM / "backtests_astock/rd_v2_breakmold_20261202/engine2_v2_true_monster_wave2"
CACHE_DIR = WORK_DIR / "_cold_cache"

THS_YOUZI_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/ths_pit_youzi_5y.parquet"
CLEAN_LHB_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/clean_lhb_5y.parquet"
FLASH_HEAT_PARQ = DATA / "pit_flash_ir_industry_heat_2021_2026.parquet"
ZT_TAPE_DB = DATA / "zt_micro_tape_5y_pit.db"
SECTOR_DAILY_PARQ = SIM / "backtest/2026-10-08-sector/sector_daily.parquet"
NAMES_MAP_JSON = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache/stock_names_map.json"
FUND_PARQ = DATA / "a_fundamentals_pit_2015_2026.parquet"
IND_CSV = DATA / "industry.csv"
V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"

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


def build_sw2_10y_panel(d: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute exact PIT daily SW2 stats across all T x S_sw2 (2015-2026)."""
    T, N = d["T"], d["N"]
    sw2 = d["sw2"]
    sw2_names = d["sw2_names"]
    S = len(sw2_names)
    unk2 = int(d["unk2"])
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

    # Cumulative index per SW2 to compute exact 3d, 5d, 10d returns & excess vs CSI300
    sw2_idx = np.cumprod(1.0 + sw2_ew.astype(np.float64), axis=0)
    def pct_chg(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float32)
        out[k:] = (arr[k:] / np.maximum(arr[:-k], 1e-6) - 1.0).astype(np.float32)
        return out

    sw2_r3 = pct_chg(sw2_idx, 3)
    sw2_r5 = pct_chg(sw2_idx, 5)
    sw2_r10 = pct_chg(sw2_idx, 10)
    sw2_zt3 = pd.DataFrame(sw2_zt).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    sw2_zt5 = pd.DataFrame(sw2_zt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    sw2_zt10 = pd.DataFrame(sw2_zt).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)

    csi_c = d["csi300_c"]
    csi_r3 = np.zeros(T, dtype=np.float32)
    csi_r5 = np.zeros(T, dtype=np.float32)
    csi_r10 = np.zeros(T, dtype=np.float32)
    csi_r3[3:] = (csi_c[3:] / np.maximum(csi_c[:-3], 1e-6) - 1.0).astype(np.float32)
    csi_r5[5:] = (csi_c[5:] / np.maximum(csi_c[:-5], 1e-6) - 1.0).astype(np.float32)
    csi_r10[10:] = (csi_c[10:] / np.maximum(csi_c[:-10], 1e-6) - 1.0).astype(np.float32)

    sw2_ex3 = sw2_r3 - csi_r3[:, None]
    sw2_ex5 = sw2_r5 - csi_r5[:, None]
    sw2_ex10 = sw2_r10 - csi_r10[:, None]

    # Daily rank among valid SW2 sectors (1 = strongest)
    valid_s = np.ones(S, dtype=bool)
    if 0 <= unk2 < S:
        valid_s[unk2] = False
    # Exclude sectors with < 3 stocks on that day from rank1-5 leader eligibility
    sw2_rank_r5 = np.full((T, S), 999, dtype=np.int16)
    sw2_rank_r10 = np.full((T, S), 999, dtype=np.int16)
    sw2_rank_zt5 = np.full((T, S), 999, dtype=np.int16)
    for t in range(T):
        vs = valid_s & (sw2_n[t] >= 3)
        idx_s = np.flatnonzero(vs)
        if len(idx_s) == 0:
            continue
        o5 = idx_s[np.argsort(-sw2_r5[t, idx_s], kind="mergesort")]
        sw2_rank_r5[t, o5] = np.arange(1, len(o5) + 1, dtype=np.int16)
        o10 = idx_s[np.argsort(-sw2_r10[t, idx_s], kind="mergesort")]
        sw2_rank_r10[t, o10] = np.arange(1, len(o10) + 1, dtype=np.int16)
        oz = idx_s[np.argsort(-(sw2_zt5[t, idx_s] + 1e-3 * sw2_r5[t, idx_s]), kind="mergesort")]
        sw2_rank_zt5[t, oz] = np.arange(1, len(oz) + 1, dtype=np.int16)

    return {
        "sw2_n": sw2_n, "sw2_zt": sw2_zt, "sw2_strong": sw2_strong, "sw2_lb2": sw2_lb2,
        "sw2_ew": sw2_ew, "sw2_r3": sw2_r3, "sw2_r5": sw2_r5, "sw2_r10": sw2_r10,
        "sw2_ex3": sw2_ex3, "sw2_ex5": sw2_ex5, "sw2_ex10": sw2_ex10,
        "sw2_zt3": sw2_zt3, "sw2_zt5": sw2_zt5, "sw2_zt10": sw2_zt10,
        "sw2_rank_r5": sw2_rank_r5, "sw2_rank_r10": sw2_rank_r10, "sw2_rank_zt5": sw2_rank_zt5,
    }


def build_flash_heat_sw2_arrays(d: dict[str, Any]) -> dict[str, np.ndarray]:
    """Load strictly causal *_t1 flash/IR/retail/broker heat mapped to (T, S_sw2)."""
    T = d["T"]
    d2i = d["d2i"]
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


def build_lhb_and_ths_maps(d: dict[str, Any]) -> dict[str, Any]:
    """
    Build clean PIT lookup tables by (ti, j) for THS youzi & Eastmoney clean LHB (2021-2026).
    Notice: LHB on date t is only published AFTER t 15:00 close!
    So EOD 14:55 buy on T must ONLY inspect ti <= T-1; T+1 09:25 open buy may inspect ti <= T.
    """
    d2i = d["d2i"]
    c2j = d["c2j"]

    # 1. THS Youzi 5Y (dedupe by preferring is_three == 0, else is_three == 1)
    ths = pd.read_parquet(
        THS_YOUZI_PARQ,
        columns=["date", "stock_code", "is_three", "all_inflow", "cap_inflow", "cap_count", "org_inflow", "org_count", "capital_icons_str"],
    )
    ths = ths.sort_values(["date", "stock_code", "is_three"], ascending=[True, True, True]).drop_duplicates(["date", "stock_code"], keep="first")
    ths_map: dict[tuple[int, int], tuple[float, float, int, float, int, int]] = {}
    for r in ths.itertuples(index=False):
        ti = d2i.get(str(r.date)[:10])
        j = c2j.get(str(r.stock_code).zfill(6))
        if ti is None or j is None:
            continue
        icons = str(r.capital_icons_str or "")
        has_fam = 1 if RE_FAMOUS_YOUZI.search(icons) else 0
        all_in = 0.0 if pd.isna(r.all_inflow) else float(r.all_inflow) / 1e4
        cap_in = 0.0 if pd.isna(r.cap_inflow) else float(r.cap_inflow) / 1e4
        org_in = 0.0 if pd.isna(r.org_inflow) else float(r.org_inflow) / 1e4
        ths_map[(int(ti), int(j))] = (all_in, cap_in, int(r.cap_count or 0), org_in, int(r.org_count or 0), has_fam)

    # 2. Clean LHB 5Y (one TRADE_ID per (date, code), preferring is_three == 0 then largest total vol)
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

    lhb_map: dict[tuple[int, int], tuple[float, float, float, float, float, float]] = {}
    # Store per (ti, j): (lhasa_buy_pct, buy_top1_pct, buy_hhi, inst_net_wan, lhb_tot_net_wan, quant_net_wan)
    for (ti_v, j_v), grp in lhb.groupby(["ti", "j"], sort=False):
        b_rows = grp[grp["side"] == "B"]
        tot_b = float(b_rows["buy_v"].sum())
        lh_b = float(b_rows.loc[b_rows["is_lhasa"], "buy_v"].sum())
        lh_pct = lh_b / tot_b if tot_b > 0 else 0.0
        b_shares = b_rows["buy_v"].to_numpy(float) / tot_b if tot_b > 0 else np.zeros(0)
        b_top1 = float(np.max(b_shares)) if len(b_shares) > 0 else 0.0
        b_hhi = float(np.sum(b_shares ** 2)) if len(b_shares) > 0 else 0.0
        inst_net = float(grp.loc[grp["is_inst"], "net_v"].sum()) / 1e4
        quant_net = float(grp.loc[grp["is_quant"], "net_v"].sum()) / 1e4
        tot_net = float(grp["net_v"].sum()) / 1e4
        lhb_map[(int(ti_v), int(j_v))] = (lh_pct, b_top1, b_hhi, inst_net, tot_net, quant_net)

    # 3. ZT Micro Tape (seal time mins from 09:30, seal_amount, open_board_count)
    zt_tape: dict[tuple[int, int], tuple[float, float, int]] = {}
    con = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    for td, sc, fst, sa, obc in con.execute("SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count FROM zt_micro_tape"):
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
        zt_tape[(int(ti_v), int(j_v))] = (float(mins), float(sa or 0.0) / 1e8, int(obc or 0))
    con.close()

    return {"ths_map": ths_map, "lhb_map": lhb_map, "zt_tape": zt_tape}


def load_hub(use_cache: bool = True) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "v2_enriched_hub.pkl"
    if use_cache and cache_path.exists():
        t0 = time.time()
        with open(cache_path, "rb") as f:
            hub = pickle.load(f)
        print(f"[Hub Cache Hit] Loaded {cache_path.name} in {time.time()-t0:.2f}s (T={hub['d']['T']}, N={hub['d']['N']}).")
        return hub

    t0 = time.time()
    print("[Hub 1/4] Loading V1 10Y PIT matrix (read-only)...")
    with open(V1_CACHE, "rb") as f:
        d = pickle.load(f)

    T, N = d["T"], d["N"]
    print(f"[Hub 2/4] Matching 5,471 stock names & computing daily amt rank / MAs / trailing highs...")
    stock_names = load_stock_names(d["codes"])

    # Daily market turnover rank (1 = highest amt on day t)
    amt = d["amt"]
    ht = d["has_trade"]
    amt_rank = np.full((T, N), 9999, dtype=np.int16)
    for t in range(T):
        idx = np.flatnonzero(ht[t] & (amt[t] > 0))
        if len(idx) > 0:
            order = idx[np.argsort(-amt[t, idx], kind="mergesort")]
            amt_rank[t, order] = np.arange(1, len(order) + 1, dtype=np.int16)

    amt_ma5 = pd.DataFrame(np.where(ht, amt, np.nan)).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)
    amt_ma20 = pd.DataFrame(np.where(ht, amt, np.nan)).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float32)
    vol_ma5 = pd.DataFrame(np.where(ht, d["vol"], np.nan)).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)
    vol_ma20 = pd.DataFrame(np.where(ht, d["vol"], np.nan)).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float32)

    print("[Hub 3/4] Building 10Y PIT SW2 panel & 5Y flash/IR heat...")
    sw2_panel = build_sw2_10y_panel(d)
    flash_sw2 = build_flash_heat_sw2_arrays(d)

    print("[Hub 4/4] Building 5Y THS youzi, clean LHB & ZT micro tape lookup...")
    aux_maps = build_lhb_and_ths_maps(d)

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
    print(f"[Hub Done] Built & cached in {time.time()-t0:.1f}s (names={len(stock_names)}/{N}, ths={len(aux_maps['ths_map'])}, lhb={len(aux_maps['lhb_map'])}, zt_tape={len(aux_maps['zt_tape'])}).")
    return hub


if __name__ == "__main__":
    h = load_hub(use_cache=False)
    print("Check sample names:", [(c, h["stock_names"].get(c)) for c in ["600611", "002693", "000158", "002583", "300339", "300641"]])
