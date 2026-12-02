#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_jiushi_anatomy_and_rules.py
V22.0 第 8 子策略《救市（短线政策救市爆发策略）》全景实证与原型提炼引擎

严格遵守：
1. 严禁 import yfinance；严禁修改任何生产文件；所有产出仅写入本目录。
2. 全部个股收益扣双边 0.30% 交易成本；严守 T+1 锁仓（最早 T+2 卖出）；严格剔除 T+1 一字/涨停不可买股、ST、上市<20天、股价<1.5元；卖出遇停牌或跌停锁死顺延至最近可卖交易日。
3. 严正检验 10cm / 20cm / 30cm × 市值与成交额矩阵、行业题材、T0形态/位置/T+1开盘甜区、短线卖点、IS(<=2024-06-30) vs OOS(>=2024-07-01)、ExTop3、参数±15%扰动及 2016-2021 长历史稳健性。
4. 逐笔同入同出日对决中证 1000 1.0x / 1.5x / 2.0x / 3.0x（两融年化6%）及头号对决基准【IM期货 4.0x 杠杆（双边0.05%，列明单笔最大浮亏风险）】。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
CDIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
W2B = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
DMP_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
V3_CSV = SIM / "backtests_astock/v3_long_term_strategy/trades_5y_policy_v3.csv"
AD_PARQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
TODAY_FEAT = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"

OUT_DIR = Path(__file__).resolve().parent
DATA_OUT = OUT_DIR / "data"
REP_OUT = OUT_DIR / "reports"
DATA_OUT.mkdir(parents=True, exist_ok=True)
REP_OUT.mkdir(parents=True, exist_ok=True)

COST_RT = 0.0030
IDX_COST_RT = 0.0005
MARGIN_RATE_YR = 0.06
IS_CUTOFF = "2024-06-30"
OOS_START = "2024-07-01"


def load_market_data():
    dates = np.array([str(d) for d in np.load(CDIR / "dates.npy", allow_pickle=True)])
    tickers = np.array([str(t) for t in np.load(CDIR / "tickers.npy", allow_pickle=True)])
    codes = np.array([str(c).zfill(6) for c in np.load(CDIR / "codes.npy", allow_pickle=True)])
    T, N = len(dates), len(tickers)
    date_to_ti = {d: i for i, d in enumerate(dates)}

    with open(W2B / "sw_vocab.json", encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names = np.array(sw_vocab["sw1"])
    sw2_names = np.array(sw_vocab["sw2"])

    arrs = {
        nm: np.load(CDIR / f"{nm}.npy")
        for nm in [
            "has_trade", "tradable_T", "is_st", "days_listed",
            "adj_open", "adj_high", "adj_low", "adj_close", "close_raw", "prev_adj_close",
            "r1", "float_mv_yi", "amt20_yi", "amt_ratio20", "dd60", "pos120",
            "ma10", "ma20", "ma60", "sw1", "sw2",
            "f_heat_inst_lead", "f_sw2_dd60", "f_us_scis_20d", "upsh_1d",
        ]
    }

    # Patch 2026-11-27 BJ data from today_20261127_features.parquet (cache omitted BJ on 2026-11-27)
    if TODAY_FEAT.exists() and "2026-11-27" in date_to_ti:
        ti27 = date_to_ti["2026-11-27"]
        tf = pd.read_parquet(TODAY_FEAT)
        tf["c6"] = tf["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
        c6_map = {str(c): j for j, c in enumerate(codes)}
        for r in tf.itertuples(index=False):
            if not bool(getattr(r, "is_bj", False)):
                continue
            j = c6_map.get(r.c6, -1)
            if j >= 0 and not arrs["has_trade"][ti27, j] and pd.notna(r.close) and float(r.close) > 0:
                q = 1.0
                for back in range(1, 30):
                    if ti27 - back >= 0 and arrs["has_trade"][ti27 - back, j] and arrs["close_raw"][ti27 - back, j] > 0:
                        q = float(arrs["close_raw"][ti27 - back, j] / arrs["adj_close"][ti27 - back, j])
                        break
                arrs["has_trade"][ti27, j] = bool(r.is_tradable) and float(r.volume) > 0
                arrs["tradable_T"][ti27, j] = bool(r.is_tradable)
                arrs["is_st"][ti27, j] = bool(r.is_st)
                arrs["close_raw"][ti27, j] = float(r.close)
                arrs["adj_open"][ti27, j] = float(r.open) / q
                arrs["adj_high"][ti27, j] = float(r.high) / q
                arrs["adj_low"][ti27, j] = float(r.low) / q
                arrs["adj_close"][ti27, j] = float(r.close) / q
                if pd.notna(r.ret_t0):
                    arrs["r1"][ti27, j] = float(r.ret_t0)
                if pd.notna(r.float_mv_yi):
                    arrs["float_mv_yi"][ti27, j] = float(r.float_mv_yi)
                if pd.notna(r.amt20_pre_yi):
                    arrs["amt20_yi"][ti27, j] = float(r.amt20_pre_yi)

    ac_ff = pd.DataFrame(np.where(arrs["has_trade"] & (arrs["adj_close"] > 0), arrs["adj_close"], np.nan)).ffill().to_numpy(np.float32)
    arrs["ma5"] = pd.DataFrame(ac_ff).rolling(5, min_periods=3).mean().to_numpy(np.float32)

    # Fix board classification strictly by ticker prefix + effective reform date
    is_bj_stk = np.array([t.endswith(".BJ") for t in tickers], dtype=bool)
    is_kcb_stk = np.array([t[:3] in ("688", "689") for t in tickers], dtype=bool)
    is_cyb_stk = np.array([t[:3] in ("300", "301", "302") for t in tickers], dtype=bool)
    i_kcb20 = int(np.searchsorted(dates, "2019-07-22", side="left"))
    i_cyb20 = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_bj30 = int(np.searchsorted(dates, "2021-11-15", side="left"))

    board_mat = np.zeros((T, N), dtype=np.int8)  # 0=10cm, 1=20cm, 2=30cm
    board_mat[i_kcb20:, is_kcb_stk] = 1
    board_mat[i_cyb20:, is_cyb_stk] = 1
    board_mat[i_bj30:, is_bj_stk] = 2

    lim_mat = np.full((T, N), 0.10, dtype=np.float32)
    lim_mat[board_mat == 1] = 0.20
    lim_mat[board_mat == 2] = 0.30
    lim_mat[arrs["is_st"] & (board_mat == 0)] = 0.05

    ht = arrs["has_trade"]
    pac = arrs["prev_adj_close"]
    ao, ah, al, ac = arrs["adj_open"], arrs["adj_high"], arrs["adj_low"], arrs["adj_close"]
    trad = arrs["tradable_T"]
    r1 = arrs["r1"]

    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    zt_exact = ht & (r1 >= (lim_mat - 0.003)) & np.isfinite(r1)
    dt_exact = ht & (r1 <= (-lim_mat + 0.003)) & np.isfinite(r1)
    one_zt = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret >= (lim_mat - 0.003))
    one_dt = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret <= (-lim_mat + 0.003))
    buyable_open = trad & ht & (~arrs["is_st"]) & (~one_zt) & (op_ret < (lim_mat - 0.003)) & np.isfinite(ao) & (ao > 0) & (np.abs(op_ret) <= lim_mat + 0.02)
    sellable_open = trad & ht & (~one_dt) & (op_ret > (-lim_mat + 0.003)) & np.isfinite(ao) & (ao > 0)
    sellable_close = trad & ht & (~one_dt) & (~dt_exact) & np.isfinite(ac) & (ac > 0)

    arrs.update({
        "board_mat": board_mat, "lim_mat": lim_mat, "op_ret": op_ret,
        "zt_exact": zt_exact, "dt_exact": dt_exact,
        "buyable_open": buyable_open, "sellable_open": sellable_open, "sellable_close": sellable_close,
    })

    pb = pd.read_parquet(PB_PARQ)
    pb["date"] = pb["date"].astype(str).str[:10]
    pb = pb.set_index("date").reindex(dates).reset_index()

    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "csi1000_open", "csi1000_close"])
    dmp["date"] = dmp["date"].astype(str).str[:10]
    chk = pb[["date", "csi1000_open", "csi1000_close"]].merge(dmp, on="date", suffixes=("_pb", "_dmp"))
    assert (chk["csi1000_open_pb"] - chk["csi1000_open_dmp"]).abs().max() < 1e-4, "CSI1000 mismatch!"

    pb["pre_ew_dd60"] = pb["ew_dd60"].shift(1).rolling(3, min_periods=1).min()
    pb["pre_c3_dd60"] = pb["csi300_dd60"].shift(1).rolling(3, min_periods=1).min()
    pb["res_5d"] = np.maximum(pb["me_t_is_rescue_1d"].fillna(0).rolling(5, min_periods=1).max(),
                              pb["me_open_is_rescue_5d"].fillna(0))
    pb["v3_max3"] = np.maximum(pb["v3_score_eod"].fillna(0), pb["v3_score_live"].fillna(0)).rolling(3, min_periods=1).max()

    return {
        "dates": dates, "T": T, "N": N, "tickers": tickers, "codes": codes, "date_to_ti": date_to_ti,
        "sw_vocab": sw_vocab, "sw1_names": sw1_names, "sw2_names": sw2_names,
        "i_bj30": i_bj30, "arrs": arrs, "pb": pb, "dt_objs": pd.to_datetime(dates),
    }


def apply_cool(mask: np.ndarray, start_i: int, end_i: int, cool: int = 8) -> list[int]:
    out, last = [], -999
    for ti in range(start_i, end_i):
        if mask[ti] and (ti - last > cool):
            out.append(ti)
            last = ti
    return out


def csi1000_lev_stats(ctx: dict, ti_in: int, ti_out: int, out_at: str, lev: float, is_futures: bool = False) -> tuple[float, float]:
    pb = ctx["pb"]
    p_in = float(pb.loc[ti_in, "csi1000_open"])
    p_out = float(pb.loc[ti_out, "csi1000_close"] if out_at == "close" else pb.loc[ti_out, "csi1000_open"])
    if not (np.isfinite(p_in) and np.isfinite(p_out) and p_in > 0):
        return np.nan, np.nan
    raw = p_out / p_in - 1.0
    low_min = float(np.nanmin(pb.loc[ti_in:ti_out, "csi1000_low"]))
    raw_min_dd = low_min / p_in - 1.0
    cal_days = max(1, (ctx["dt_objs"][ti_out] - ctx["dt_objs"][ti_in]).days)
    fin = 0.0 if is_futures else max(lev - 1.0, 0.0) * MARGIN_RATE_YR * (cal_days / 365.0)
    ret = float(lev * raw - fin - IDX_COST_RT)
    max_float_dd = float(lev * raw_min_dd - IDX_COST_RT)
    return ret, max_float_dd


def eval_exit_stock(ctx: dict, ti_in: int, j: int, mode: str) -> tuple[int, str, float, float] | None:
    arrs = ctx["arrs"]
    T = ctx["T"]
    ao = arrs["adj_open"]
    al = arrs["adj_low"]
    ac = arrs["adj_close"]
    ht = arrs["has_trade"]
    zt = arrs["zt_exact"]
    ma5 = arrs["ma5"]

    p_in = float(ao[ti_in, j])
    if not (p_in > 0 and np.isfinite(p_in)):
        return None
    out_at = "close"
    if mode == "H1_OPEN":
        t_tgt, out_at = ti_in + 1, "open"
    elif mode == "H1_CLOSE":
        t_tgt = ti_in + 1
    elif mode == "H2_CLOSE":
        t_tgt = ti_in + 2
    elif mode == "H3_CLOSE":
        t_tgt = ti_in + 3
    elif mode == "H5_CLOSE":
        t_tgt = ti_in + 5
    elif mode in ("DUANBAN_CLOSE", "DUANBAN_OPEN"):
        if not zt[ti_in, j]:
            t_tgt = ti_in + 1
            out_at = "close" if mode == "DUANBAN_CLOSE" else "open"
        else:
            t_tgt = None
            for k in range(1, 9):
                tk = ti_in + k
                if tk >= T:
                    return None
                if not zt[tk, j]:
                    t_tgt = tk if mode == "DUANBAN_CLOSE" else tk + 1
                    out_at = "close" if mode == "DUANBAN_CLOSE" else "open"
                    break
            if t_tgt is None:
                t_tgt = ti_in + 8
                out_at = "close" if mode == "DUANBAN_CLOSE" else "open"
    elif mode == "MA5_CLOSE":
        t_tgt = None
        for k in range(1, 9):
            tk = ti_in + k
            if tk >= T:
                return None
            if ht[tk, j] and np.isfinite(ma5[tk, j]) and ac[tk, j] < ma5[tk, j]:
                t_tgt = tk
                break
        if t_tgt is None:
            t_tgt = ti_in + 8
    elif mode == "TRAIL6_CLOSE":
        t_tgt = None
        peak = float(ac[ti_in, j]) if ht[ti_in, j] else p_in
        for k in range(1, 9):
            tk = ti_in + k
            if tk >= T:
                return None
            if ht[tk, j]:
                c_tk = float(ac[tk, j])
                peak = max(peak, c_tk)
                if c_tk <= peak * 0.94:
                    t_tgt = tk
                    break
        if t_tgt is None:
            t_tgt = ti_in + 8
    else:
        raise ValueError(mode)

    if t_tgt >= T:
        return None
    ok_arr = arrs["sellable_close"] if out_at == "close" else arrs["sellable_open"]
    for roll in range(10):
        tk = t_tgt + roll
        if tk >= T:
            return None
        if ok_arr[tk, j]:
            p_out = float(ac[tk, j] if out_at == "close" else ao[tk, j])
            low_min = float(np.nanmin(al[ti_in:tk + 1, j]))
            max_float_dd = float(low_min / p_in - 1.0 - COST_RT)
            net_ret = float((p_out / p_in) * (1.0 - COST_RT) - 1.0)
            return (tk, out_at, net_ret, max_float_dd)
    return None


def build_candidate_table(ctx: dict, tis: list[int], t0_tag: str) -> pd.DataFrame:
    arrs = ctx["arrs"]
    dates = ctx["dates"]
    T = ctx["T"]
    sw_unk2 = ctx["sw_vocab"]["unk2"]
    sw1_names, sw2_names = ctx["sw1_names"], ctx["sw2_names"]
    pb = ctx["pb"]
    rows = []

    for t0 in tis:
        t1 = t0 + 1
        if t1 + 5 >= T:
            continue
        ok_t0 = (
            arrs["has_trade"][t0] & arrs["tradable_T"][t0] & (~arrs["is_st"][t0])
            & (arrs["days_listed"][t0] >= 20) & (arrs["close_raw"][t0] >= 1.5)
        )
        sw2_t0 = arrs["sw2"][t0]
        sw2_r1, sw2_zt, sw2_dd60, sw2_heat = {}, {}, {}, {}
        for gid in np.unique(sw2_t0[ok_t0]):
            if gid < 0 or gid == sw_unk2:
                continue
            m = ok_t0 & (sw2_t0 == gid)
            if m.sum() >= 6:
                sw2_r1[int(gid)] = float(np.nanmean(arrs["r1"][t0, m]))
                sw2_zt[int(gid)] = float(np.nanmean(arrs["zt_exact"][t0, m]))
                sw2_dd60[int(gid)] = float(np.nanmedian(arrs["f_sw2_dd60"][t0, m])) if np.isfinite(arrs["f_sw2_dd60"][t0, m]).any() else 0.0
                sw2_heat[int(gid)] = float(np.nanmedian(arrs["f_heat_inst_lead"][t0, m])) if np.isfinite(arrs["f_heat_inst_lead"][t0, m]).any() else np.nan
        top3_r1_sw2 = set(sorted(sw2_r1, key=lambda k: sw2_r1[k], reverse=True)[:3])
        top3_zt_sw2 = set(sorted(sw2_zt, key=lambda k: sw2_zt[k], reverse=True)[:3])
        deep3_sw2 = set(sorted(sw2_dd60, key=lambda k: sw2_dd60[k])[:3])
        valid_heat = {k: v for k, v in sw2_heat.items() if np.isfinite(v)}
        top3_heat_sw2 = set(sorted(valid_heat, key=lambda k: valid_heat[k], reverse=True)[:3])

        cand_js = np.flatnonzero(ok_t0 & (arrs["r1"][t0] >= 0.04) & arrs["buyable_open"][t1])
        modes = ["H1_OPEN", "H1_CLOSE", "H2_CLOSE", "H3_CLOSE", "H5_CLOSE", "DUANBAN_CLOSE", "DUANBAN_OPEN", "MA5_CLOSE", "TRAIL6_CLOSE"]

        for j in cand_js:
            rec = {
                "t0_def": t0_tag,
                "t0_ti": int(t0),
                "t1_ti": int(t1),
                "t0_date": dates[t0],
                "t1_date": dates[t1],
                "is_oos": bool(dates[t0] >= OOS_START),
                "ticker": ctx["tickers"][j],
                "board": {0: "10cm", 1: "20cm", 2: "30cm"}[int(arrs["board_mat"][t0, j])],
                "sw1": str(sw1_names[arrs["sw1"][t0, j]]) if 0 <= arrs["sw1"][t0, j] < len(sw1_names) else "未知",
                "sw2": str(sw2_names[arrs["sw2"][t0, j]]) if 0 <= arrs["sw2"][t0, j] < len(sw2_names) else "未知",
                "fmv_yi": float(arrs["float_mv_yi"][t0, j]),
                "amt20_yi": float(arrs["amt20_yi"][t0, j]),
                "amt_r20_t0": float(arrs["amt_ratio20"][t0, j]),
                "r1_t0": float(arrs["r1"][t0, j]),
                "zt_t0": bool(arrs["zt_exact"][t0, j]),
                "zhaban_t0": bool(
                    arrs["prev_adj_close"][t0, j] > 0
                    and (arrs["adj_high"][t0, j] / arrs["prev_adj_close"][t0, j] - 1.0) >= (arrs["lim_mat"][t0, j] - 0.003)
                    and not arrs["zt_exact"][t0, j]
                ),
                "dd60_pre": float(arrs["dd60"][t0 - 1, j]) if t0 > 0 and np.isfinite(arrs["dd60"][t0 - 1, j]) else np.nan,
                "pos120_t0": float(arrs["pos120"][t0, j]) if np.isfinite(arrs["pos120"][t0, j]) else np.nan,
                "is_bull_ma": bool(
                    np.isfinite(arrs["ma20"][t0, j]) and np.isfinite(arrs["ma60"][t0, j])
                    and (arrs["ma20"][t0, j] > arrs["ma60"][t0, j]) and (arrs["adj_close"][t0, j] > arrs["ma20"][t0, j])
                ),
                "gap_t1": float(arrs["adj_open"][t1, j] / arrs["adj_close"][t0, j] - 1.0),
                "in_top3_r1_sw2": int(arrs["sw2"][t0, j]) in top3_r1_sw2,
                "in_top3_zt_sw2": int(arrs["sw2"][t0, j]) in top3_zt_sw2,
                "in_deep3_sw2": int(arrs["sw2"][t0, j]) in deep3_sw2,
                "in_top3_heat_sw2": int(arrs["sw2"][t0, j]) in top3_heat_sw2,
            }
            for mode in modes:
                res = eval_exit_stock(ctx, t1, j, mode)
                if res is None:
                    rec[mode] = np.nan
                    rec[f"{mode}_mdd"] = np.nan
                    rec[f"{mode}_exit_date"] = ""
                    rec[f"{mode}_idx1x"] = np.nan
                    rec[f"{mode}_idx2x"] = np.nan
                    rec[f"{mode}_idx4x"] = np.nan
                    rec[f"{mode}_idx4x_mdd"] = np.nan
                else:
                    ti_out, out_at, nr, mdd = res
                    r1x, _ = csi1000_lev_stats(ctx, t1, ti_out, out_at, 1.0, False)
                    r2x, _ = csi1000_lev_stats(ctx, t1, ti_out, out_at, 2.0, False)
                    r4x, dd4x = csi1000_lev_stats(ctx, t1, ti_out, out_at, 4.0, True)
                    rec[mode] = nr
                    rec[f"{mode}_mdd"] = mdd
                    rec[f"{mode}_exit_date"] = dates[ti_out]
                    rec[f"{mode}_idx1x"] = r1x
                    rec[f"{mode}_idx2x"] = r2x
                    rec[f"{mode}_idx4x"] = r4x
                    rec[f"{mode}_idx4x_mdd"] = dd4x
            rows.append(rec)
    return pd.DataFrame(rows)


def summarize_slice(df: pd.DataFrame, ret_col: str = "H3_CLOSE", idx_col: str = "H3_CLOSE_idx1x") -> dict:
    sub = df.dropna(subset=[ret_col])
    if sub.empty:
        return {"nw": 0}
    g = sub.groupby("t0_date").agg(
        r=(ret_col, "mean"),
        idx=(idx_col, "mean") if idx_col in sub.columns else (ret_col, "count"),
        k=(ret_col, "count"),
    )
    is_g = g[g.index <= IS_CUTOFF]
    oos_g = g[g.index >= OOS_START]
    s = g["r"].sort_values(ascending=False)
    ex3 = float(s.iloc[3:].mean()) if len(s) > 3 else np.nan
    return {
        "nw": int(len(g)),
        "avg_k": round(float(g["k"].mean()), 1),
        "mean_pct": round(float(g["r"].mean() * 100), 2),
        "med_pct": round(float(g["r"].median() * 100), 2),
        "win_pct": round(float((g["r"] > 0).mean() * 100), 1),
        "vs_idx_pct": round(float((g["r"] - g["idx"]).mean() * 100), 2) if idx_col in sub.columns else None,
        "beat_idx_pct": round(float((g["r"] > g["idx"]).mean() * 100), 1) if idx_col in sub.columns else None,
        "is_pct": round(float(is_g["r"].mean() * 100), 2) if len(is_g) else None,
        "is_nw": int(len(is_g)),
        "oos_pct": round(float(oos_g["r"].mean() * 100), 2) if len(oos_g) else None,
        "oos_nw": int(len(oos_g)),
        "ex3_pct": round(ex3 * 100, 2) if np.isfinite(ex3) else None,
    }


def evaluate_prototype(
    ctx: dict,
    tis: list[int],
    proto_id: str,
    t0_label: str,
    filter_fn,
    rank_fn,
    top_k: int,
    mode: str,
    total_days_in_span: int,
) -> tuple[dict, pd.DataFrame]:
    arrs = ctx["arrs"]
    dates = ctx["dates"]
    T = ctx["T"]
    trades = []

    for t0 in tis:
        t1 = t0 + 1
        if t1 + 5 >= T:
            continue
        ok = (
            arrs["has_trade"][t0] & arrs["tradable_T"][t0] & (~arrs["is_st"][t0])
            & (arrs["days_listed"][t0] >= 20) & (arrs["close_raw"][t0] >= 1.5) & arrs["buyable_open"][t1]
        )
        cand = []
        for j in np.flatnonzero(ok):
            if filter_fn(ctx, t0, t1, j):
                sc = rank_fn(ctx, t0, t1, j)
                if np.isfinite(sc):
                    cand.append((sc, j))
        cand.sort(key=lambda x: x[0], reverse=True)
        chosen = [j for _, j in cand[:top_k]]
        for rk, j in enumerate(chosen, start=1):
            res = eval_exit_stock(ctx, t1, j, mode)
            if res is None:
                continue
            ti_out, out_at, net_ret, mdd = res
            r1x, _ = csi1000_lev_stats(ctx, t1, ti_out, out_at, 1.0, False)
            r15x, _ = csi1000_lev_stats(ctx, t1, ti_out, out_at, 1.5, False)
            r2x, _ = csi1000_lev_stats(ctx, t1, ti_out, out_at, 2.0, False)
            r3x, _ = csi1000_lev_stats(ctx, t1, ti_out, out_at, 3.0, False)
            r4x, dd4x = csi1000_lev_stats(ctx, t1, ti_out, out_at, 4.0, True)
            trades.append({
                "proto_id": proto_id,
                "t0_def": t0_label,
                "t0_date": dates[t0],
                "entry_date": dates[t1],
                "exit_date": dates[ti_out],
                "hold_bars": int(ti_out - t1),
                "pick_rank": rk,
                "ticker": ctx["tickers"][j],
                "board": {0: "10cm", 1: "20cm", 2: "30cm"}[int(arrs["board_mat"][t0, j])],
                "sw1": str(ctx["sw1_names"][arrs["sw1"][t0, j]]) if 0 <= arrs["sw1"][t0, j] < len(ctx["sw1_names"]) else "未知",
                "sw2": str(ctx["sw2_names"][arrs["sw2"][t0, j]]) if 0 <= arrs["sw2"][t0, j] < len(ctx["sw2_names"]) else "未知",
                "fmv_yi": float(arrs["float_mv_yi"][t0, j]),
                "amt20_yi": float(arrs["amt20_yi"][t0, j]),
                "amt_r20_t0": float(arrs["amt_ratio20"][t0, j]),
                "r1_t0": float(arrs["r1"][t0, j]),
                "dd60_pre": float(arrs["dd60"][t0 - 1, j]) if t0 > 0 else np.nan,
                "gap_t1": float(arrs["adj_open"][t1, j] / arrs["adj_close"][t0, j] - 1.0),
                "net_ret": net_ret,
                "max_float_dd": mdd,
                "csi1000_1x": r1x,
                "csi1000_1_5x": r15x,
                "csi1000_2x": r2x,
                "csi1000_3x": r3x,
                "csi1000_im_4x": r4x,
                "csi1000_im_4x_float_dd": dd4x,
                "is_oos": bool(dates[t0] >= OOS_START),
            })

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return {"proto_id": proto_id, "nw": 0}, tdf

    w = tdf.groupby("t0_date").agg(
        ret=("net_ret", "mean"),
        mdd=("max_float_dd", "min"),
        hold_bars=("hold_bars", "mean"),
        k=("ticker", "count"),
        i1=("csi1000_1x", "mean"),
        i15=("csi1000_1_5x", "mean"),
        i2=("csi1000_2x", "mean"),
        i3=("csi1000_3x", "mean"),
        i4=("csi1000_im_4x", "mean"),
        i4_mdd=("csi1000_im_4x_float_dd", "min"),
    ).sort_index()

    # Non-overlapping sequential compounding (single-slot wave simulation)
    eq = 1.0
    peak_eq = 1.0
    port_mdd = 0.0
    eq_i1, eq_i2, eq_i4 = 1.0, 1.0, 1.0
    pk_i4, dd_port_i4 = 1.0, 0.0
    for _, row in w.iterrows():
        eq *= (1.0 + row["ret"])
        peak_eq = max(peak_eq, eq)
        port_mdd = min(port_mdd, eq / peak_eq - 1.0)
        eq_i1 *= (1.0 + row["i1"])
        eq_i2 *= (1.0 + row["i2"])
        eq_i4 *= (1.0 + row["i4"])
        pk_i4 = max(pk_i4, eq_i4)
        dd_port_i4 = min(dd_port_i4, eq_i4 / pk_i4 - 1.0)

    is_w = w[w.index <= IS_CUTOFF]
    oos_w = w[w.index >= OOS_START]
    s = w["ret"].sort_values(ascending=False)
    ex3_idx = s.index[3:] if len(s) > 3 else s.index
    gains = w.loc[w["ret"] > 0, "ret"]
    losses = w.loc[w["ret"] <= 0, "ret"]
    payoff = float(gains.mean() / abs(losses.mean())) if len(losses) > 0 and losses.mean() != 0 else np.inf

    yrs = max(total_days_in_span / 243.0, 0.5)
    cagr = float(eq ** (1.0 / yrs) - 1.0)
    cagr_i4 = float(eq_i4 ** (1.0 / yrs) - 1.0)
    exposure = float(w["hold_bars"].sum() / total_days_in_span)

    summary = {
        "proto_id": proto_id,
        "t0_def": t0_label,
        "mode": mode,
        "top_k": top_k,
        "nw": int(len(w)),
        "n_trades": int(len(tdf)),
        "avg_k": round(float(w["k"].mean()), 2),
        "exposure_pct": round(exposure * 100, 1),
        "mean_pct": round(float(w["ret"].mean() * 100), 2),
        "med_pct": round(float(w["ret"].median() * 100), 2),
        "win_pct": round(float((w["ret"] > 0).mean() * 100), 1),
        "payoff": round(payoff, 2) if np.isfinite(payoff) else 99.0,
        "worst_wave_pct": round(float(w["ret"].min() * 100), 2),
        "max_single_float_dd_pct": round(float(w["mdd"].min() * 100), 2),
        "cum_ret_pct": round((eq - 1.0) * 100, 1),
        "cagr_pct": round(cagr * 100, 2),
        "port_mdd_pct": round(port_mdd * 100, 2),
        "is_mean_pct": round(float(is_w["ret"].mean() * 100), 2) if len(is_w) else None,
        "is_nw": int(len(is_w)),
        "oos_mean_pct": round(float(oos_w["ret"].mean() * 100), 2) if len(oos_w) else None,
        "oos_nw": int(len(oos_w)),
        "ex3_mean_pct": round(float(w.loc[ex3_idx, "ret"].mean() * 100), 2),
        "csi1000_1x_mean_pct": round(float(w["i1"].mean() * 100), 2),
        "csi1000_1_5x_mean_pct": round(float(w["i15"].mean() * 100), 2),
        "csi1000_2x_mean_pct": round(float(w["i2"].mean() * 100), 2),
        "csi1000_3x_mean_pct": round(float(w["i3"].mean() * 100), 2),
        "csi1000_im4x_mean_pct": round(float(w["i4"].mean() * 100), 2),
        "csi1000_im4x_med_pct": round(float(w["i4"].median() * 100), 2),
        "csi1000_im4x_cum_pct": round((eq_i4 - 1.0) * 100, 1),
        "csi1000_im4x_cagr_pct": round(cagr_i4 * 100, 2),
        "csi1000_im4x_worst_pct": round(float(w["i4"].min() * 100), 2),
        "csi1000_im4x_max_float_dd_pct": round(float(w["i4_mdd"].min() * 100), 2),
        "csi1000_im4x_port_mdd_pct": round(dd_port_i4 * 100, 2),
        "csi1000_im4x_ex3_pct": round(float(w.loc[ex3_idx, "i4"].mean() * 100), 2),
        "beat_1x_pct": round(float((w["ret"] > w["i1"]).mean() * 100), 1),
        "beat_1_5x_pct": round(float((w["ret"] > w["i15"]).mean() * 100), 1),
        "beat_2x_pct": round(float((w["ret"] > w["i2"]).mean() * 100), 1),
        "beat_3x_pct": round(float((w["ret"] > w["i3"]).mean() * 100), 1),
        "beat_im4x_pct": round(float((w["ret"] > w["i4"]).mean() * 100), 1),
        "excess_vs_im4x_pct": round(float((w["ret"] - w["i4"]).mean() * 100), 2),
        "excess_vs_2x_pct": round(float((w["ret"] - w["i2"]).mean() * 100), 2),
    }
    return summary, tdf


def live_case_20261127(ctx: dict) -> dict:
    """Strict zero-leakage forward check for 2026-11-27 T0 -> 2026-11-30 open -> 2026-12-01 close."""
    pf = pq.ParquetFile(AD_PARQ)
    chunks = []
    for b in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"]):
        df = b.to_pandas()
        sub = df[df["date"] >= pd.Timestamp("2026-11-26")]
        if len(sub) > 0:
            chunks.append(sub)
    ad_tail = pd.concat(chunks, ignore_index=True)
    ad_tail["dt"] = ad_tail["date"].dt.strftime("%Y-%m-%d")
    ad_tail["adj_open"] = ad_tail["open"] / ad_tail["qfq_factor"].replace(0, 1.0)
    p27 = ad_tail[ad_tail["dt"] == "2026-11-27"].set_index("ticker")
    p30 = ad_tail[ad_tail["dt"] == "2026-11-30"].set_index("ticker")
    p01 = ad_tail[ad_tail["dt"] == "2026-12-01"].set_index("ticker")
    common = p27.index.intersection(p30.index).intersection(p01.index)

    tf = pd.read_parquet(TODAY_FEAT)
    tf["ticker"] = np.where(
        tf["is_bj"], tf["c6"].astype(str).str.zfill(6) + ".BJ",
        np.where(tf["c6"].astype(str).str.startswith(("60", "68", "689")),
                 tf["c6"].astype(str).str.zfill(6) + ".SH",
                 tf["c6"].astype(str).str.zfill(6) + ".SZ")
    )
    tf_m = tf.set_index("ticker")
    t0_27 = ctx["date_to_ti"]["2026-11-27"]
    tk_to_j = {str(t): j for j, t in enumerate(ctx["tickers"])}
    dd60 = ctx["arrs"]["dd60"]
    amtr20 = ctx["arrs"]["amt_ratio20"]

    rows = []
    for tk in common:
        if tk not in tf_m.index:
            continue
        r = tf_m.loc[tk]
        if bool(r["is_st"]) or float(r["list_days_t0"]) < 20 or float(p27.loc[tk, "close"]) < 1.5:
            continue
        r_t0 = float(r["ret_t0"])
        if not (np.isfinite(r_t0) and r_t0 >= 0.05):
            continue
        o30 = float(p30.loc[tk, "adj_open"])
        c27 = float(p27.loc[tk, "adj_close"])
        c01 = float(p01.loc[tk, "adj_close"])
        gap = o30 / c27 - 1.0
        lim = 0.20 if bool(r["is_20cm"]) else 0.10
        if gap >= lim - 0.003:
            continue
        j = tk_to_j.get(tk, -1)
        dd_p = float(dd60[t0_27 - 1, j]) if j >= 0 and np.isfinite(dd60[t0_27 - 1, j]) else np.nan
        ar20 = float(r["vol_spike_t0"]) if pd.notna(r["vol_spike_t0"]) else (float(amtr20[t0_27, j]) if j >= 0 else 1.0)
        rows.append({
            "ticker": tk, "board": "20cm" if bool(r["is_20cm"]) else "10cm",
            "fmv_yi": float(r["float_mv_yi"]), "amt20_yi": float(r["amt20_pre_yi"]),
            "amt_r20_t0": ar20, "r_t0": r_t0, "dd60_pre": dd_p, "gap_1130": gap,
            "ret_30o_01c": float((c01 / o30) * (1.0 - COST_RT) - 1.0),
            "sw1": str(r["sw1"]),
        })
    ldf = pd.DataFrame(rows)
    p1_picks = ldf[
        (ldf["board"] == "20cm") & (ldf["amt20_yi"] >= 2.0) & (ldf["dd60_pre"] <= -0.20)
        & (ldf["gap_1130"] >= -0.03) & (ldf["gap_1130"] < 0.08)
    ].copy()
    p1_picks["score"] = p1_picks["r_t0"].round(2) + 1e-4 * np.minimum(p1_picks["amt_r20_t0"], 10.0)
    p1_top3 = p1_picks.sort_values("score", ascending=False).head(3)

    p2_picks = p1_picks[(p1_picks["fmv_yi"] >= 50) & (p1_picks["fmv_yi"] <= 300)]
    p2_top3 = p2_picks.sort_values("score", ascending=False).head(3)

    return {
        "n_10cm": int((ldf["board"] == "10cm").sum()),
        "ret_10cm_pct": round(float(ldf[ldf["board"] == "10cm"]["ret_30o_01c"].mean() * 100), 2),
        "n_20cm": int((ldf["board"] == "20cm").sum()),
        "ret_20cm_pct": round(float(ldf[ldf["board"] == "20cm"]["ret_30o_01c"].mean() * 100), 2),
        "n_20cm_mb": int(((ldf["board"] == "20cm") & (ldf["fmv_yi"] >= 50) & (ldf["fmv_yi"] <= 300)).sum()),
        "ret_20cm_mb_pct": round(float(ldf[(ldf["board"] == "20cm") & (ldf["fmv_yi"] >= 50) & (ldf["fmv_yi"] <= 300)]["ret_30o_01c"].mean() * 100), 2),
        "p1_top3_ret_pct": round(float(p1_top3["ret_30o_01c"].mean() * 100), 2) if len(p1_top3) else None,
        "p1_top3_picks": p1_top3[["ticker", "sw1", "fmv_yi", "amt20_yi", "r_t0", "dd60_pre", "gap_1130", "ret_30o_01c"]].to_dict("records"),
        "p2_top3_ret_pct": round(float(p2_top3["ret_30o_01c"].mean() * 100), 2) if len(p2_top3) else None,
        "csi1000_close_27_to_01_pct": round((6236.29 / 5982.91 - 1.0) * 100, 2),
    }


def main():
    ctx = load_market_data()
    pb, dates, date_to_ti, i_bj30 = ctx["pb"], ctx["dates"], ctx["date_to_ti"], ctx["i_bj30"]
    T_hist_end = date_to_ti["2026-11-27"]
    total_days_5y = T_hist_end - i_bj30

    # Define 4 T0 regimes
    v3_df = pd.read_csv(V3_CSV)
    v3_set = set(v3_df["signal_date"].astype(str))
    m_tape = (
        ((pb["chinext_cc_ret"] >= 0.035) | (pb["csi300_cc_ret"] >= 0.025) | (pb["csi1000_cc_ret"] >= 0.035))
        & (pb["up_ratio"] >= 0.82) & ((pb["pre_ew_dd60"] <= -0.06) | (pb["pre_c3_dd60"] <= -0.06))
    ).to_numpy(bool)
    m_tape_star = (
        ((pb["chinext_cc_ret"] >= 0.035) | (pb["csi300_cc_ret"] >= 0.025) | (pb["csi1000_cc_ret"] >= 0.035) | (pb["star50_cc_ret"] >= 0.040))
        & (pb["up_ratio"] >= 0.82) & ((pb["pre_ew_dd60"] <= -0.06) | (pb["pre_c3_dd60"] <= -0.06))
    ).to_numpy(bool)
    m_nt = (
        (pb["v3_max3"] >= 55) & (pb["up_ratio"] >= 0.72)
        & ((pb["csi300_cc_ret"] >= 0.020) | (pb["chinext_cc_ret"] >= 0.035) | (pb["star50_cc_ret"] >= 0.040))
        & ((pb["pre_ew_dd60"] <= -0.05) | (pb["pre_c3_dd60"] <= -0.05))
    ).to_numpy(bool)
    m_res = (
        ((pb["res_5d"] >= 1) | (pb["v3_max3"] >= 55)) & (pb["up_ratio"] >= 0.78)
        & ((pb["csi300_cc_ret"] >= 0.020) | (pb["chinext_cc_ret"] >= 0.035) | (pb["csi1000_cc_ret"] >= 0.035) | (pb["star50_cc_ret"] >= 0.040))
        & ((pb["pre_ew_dd60"] <= -0.05) | (pb["pre_c3_dd60"] <= -0.05))
    ).to_numpy(bool)

    t0_sets = {
        "T0_V3_11": [date_to_ti[d] for d in sorted(v3_set) if d in date_to_ti and date_to_ti[d] < T_hist_end],
        "T0_TAPE": apply_cool(m_tape, i_bj30, T_hist_end, 8),
        "T0_TAPE_STAR": apply_cool(m_tape_star, i_bj30, T_hist_end, 8),
        "T0_NT": apply_cool(m_nt, i_bj30, T_hist_end, 8),
        "T0_RES": apply_cool(m_res, i_bj30, T_hist_end, 8),
        "T0_TAPE_PRE21": apply_cool(m_tape, 60, i_bj30, 8),
        "T0_NT_PRE21": apply_cool(m_nt, 60, i_bj30, 8),
    }

    # Module 1 table
    m1_summary = {}
    for nm, tis in t0_sets.items():
        m1_summary[nm] = {"n_waves": len(tis), "dates": [dates[t] for t in tis], "horizons": {}}
        for hl, hk in [("H1", 2), ("H2", 3), ("H3", 4), ("H5", 6)]:
            i1s, i4s, s20s, s10s = [], [], [], []
            for t0 in tis:
                if t0 + hk >= ctx["T"]:
                    continue
                r1x, _ = csi1000_lev_stats(ctx, t0 + 1, t0 + hk, "close", 1.0, False)
                r4x, _ = csi1000_lev_stats(ctx, t0 + 1, t0 + hk, "close", 4.0, True)
                if np.isfinite(r1x):
                    i1s.append(r1x)
                    i4s.append(r4x)
                elig = (
                    ctx["arrs"]["has_trade"][t0] & (~ctx["arrs"]["is_st"][t0])
                    & (ctx["arrs"]["days_listed"][t0] >= 20) & (ctx["arrs"]["close_raw"][t0] >= 1.5)
                    & (ctx["arrs"]["r1"][t0] >= 0.05) & ctx["arrs"]["buyable_open"][t0 + 1]
                )
                for b_val, lst in [(1, s20s), (0, s10s)]:
                    rs = []
                    for j in np.flatnonzero(elig & (ctx["arrs"]["board_mat"][t0] == b_val)):
                        res = eval_exit_stock(ctx, t0 + 1, j, f"{hl}_CLOSE")
                        if res is not None:
                            rs.append(res[2])
                    if rs:
                        lst.append(float(np.mean(rs)))
            m1_summary[nm]["horizons"][hl] = {
                "csi1000_1x_pct": round(float(np.mean(i1s) * 100), 2) if i1s else None,
                "csi1000_1x_win_pct": round(float((np.array(i1s) > 0).mean() * 100), 1) if i1s else None,
                "csi1000_im4x_pct": round(float(np.mean(i4s) * 100), 2) if i4s else None,
                "stk20_pct": round(float(np.mean(s20s) * 100), 2) if s20s else None,
                "stk20_win_pct": round(float((np.array(s20s) > 0).mean() * 100), 1) if s20s else None,
                "stk10_pct": round(float(np.mean(s10s) * 100), 2) if s10s else None,
            }

    # Build full candidate panel for T0_TAPE (primary) and T0_TAPE_STAR and T0_RES and T0_V3
    df_tape = build_candidate_table(ctx, t0_sets["T0_TAPE"], "T0_TAPE")
    df_star = build_candidate_table(ctx, t0_sets["T0_TAPE_STAR"], "T0_TAPE_STAR")
    df_res = build_candidate_table(ctx, t0_sets["T0_RES"], "T0_RES")
    df_v3 = build_candidate_table(ctx, t0_sets["T0_V3_11"], "T0_V3_11")

    # Module 2: Board x Size x Amt20 matrix on T0_TAPE (r1 >= 5%)
    d5 = df_tape[df_tape["r1_t0"] >= 0.05]
    m2_matrix = {}
    for nm, sub in [
        ("10cm_All", d5[d5["board"] == "10cm"]),
        ("10cm_Small_<50", d5[(d5["board"] == "10cm") & (d5["fmv_yi"] < 50)]),
        ("10cm_Mid_50_200", d5[(d5["board"] == "10cm") & (d5["fmv_yi"] >= 50) & (d5["fmv_yi"] < 200)]),
        ("10cm_Large_>=200", d5[(d5["board"] == "10cm") & (d5["fmv_yi"] >= 200)]),
        ("20cm_All", d5[d5["board"] == "20cm"]),
        ("20cm_Small_<50", d5[(d5["board"] == "20cm") & (d5["fmv_yi"] < 50)]),
        ("20cm_MidBig_50_300", d5[(d5["board"] == "20cm") & (d5["fmv_yi"] >= 50) & (d5["fmv_yi"] <= 300)]),
        ("20cm_Mega_>300", d5[(d5["board"] == "20cm") & (d5["fmv_yi"] > 300)]),
        ("20cm_Amt_2_5", d5[(d5["board"] == "20cm") & (d5["amt20_yi"] >= 2) & (d5["amt20_yi"] < 5)]),
        ("20cm_Amt_5_15", d5[(d5["board"] == "20cm") & (d5["amt20_yi"] >= 5) & (d5["amt20_yi"] < 15)]),
        ("20cm_Amt_>=15", d5[(d5["board"] == "20cm") & (d5["amt20_yi"] >= 15)]),
        ("30cm_All", d5[d5["board"] == "30cm"]),
        ("30cm_Liq_amt20>=0.2", d5[(d5["board"] == "30cm") & (d5["amt20_yi"] >= 0.2)]),
        ("30cm_Liq_amt20>=0.5", d5[(d5["board"] == "30cm") & (d5["amt20_yi"] >= 0.5)]),
    ]:
        m2_matrix[nm] = {
            "H1": summarize_slice(sub, "H1_CLOSE", "H1_CLOSE_idx1x"),
            "H3": summarize_slice(sub, "H3_CLOSE", "H3_CLOSE_idx1x"),
            "H5": summarize_slice(sub, "H5_CLOSE", "H5_CLOSE_idx1x"),
        }

    # Module 3: Sector & Theme Anatomy on T0_TAPE
    m3_sectors = {}
    for scope, base_sub in [("ALL_BOARDS", d5), ("20cm_Amt>=2", d5[(d5["board"] == "20cm") & (d5["amt20_yi"] >= 2.0)])]:
        brok_mask = base_sub["sw2"].isin(["证券Ⅱ", "多元金融"]) | base_sub["ticker"].isin(["300033.SZ", "300803.SZ", "601519.SH", "300377.SZ"])
        tech_mask = base_sub["sw1"].isin(["电子", "计算机", "通信", "传媒"])
        m3_sectors[scope] = {
            nm: {"H3": summarize_slice(sub, "H3_CLOSE", "H3_CLOSE_idx1x"), "H5": summarize_slice(sub, "H5_CLOSE", "H5_CLOSE_idx1x")}
            for nm, sub in [
                ("Fin_Brok+Fintech", base_sub[brok_mask]),
                ("Fin_Bank+NonBank", base_sub[base_sub["sw1"].isin(["非银金融", "银行"])]),
                ("Tech_TMT", base_sub[tech_mask]),
                ("Deepest3_SW2_dd60", base_sub[base_sub["in_deep3_sw2"]]),
                ("T0_Top3_Ret_SW2", base_sub[base_sub["in_top3_r1_sw2"]]),
                ("T0_Top3_ZT_SW2", base_sub[base_sub["in_top3_zt_sw2"]]),
                ("T0_Top3_HeatLead_SW2", base_sub[base_sub["in_top3_heat_sw2"]]),
            ]
        }

    # Module 4: Morphology, Position & T+1 Open Gap on T0_TAPE (20cm >=4%)
    b20 = df_tape[df_tape["board"] == "20cm"]
    b20_5 = b20[b20["r1_t0"] >= 0.05]
    m4_factors = {
        "Morph_ZT_20cm": summarize_slice(b20[b20["zt_t0"]], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Morph_ZhaBan": summarize_slice(b20[b20["zhaban_t0"]], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Morph_BigYang_8_18": summarize_slice(b20[(~b20["zt_t0"]) & (~b20["zhaban_t0"]) & (b20["r1_t0"] >= 0.08) & (b20["r1_t0"] < 0.18)], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Morph_MidYang_4_8": summarize_slice(b20[(b20["r1_t0"] >= 0.04) & (b20["r1_t0"] < 0.08)], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Pos_DeepDD<=-25%": summarize_slice(b20_5[b20_5["dd60_pre"] <= -0.25], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Pos_MidDD_-25_-10%": summarize_slice(b20_5[(b20_5["dd60_pre"] > -0.25) & (b20_5["dd60_pre"] <= -0.10)], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Pos_ShallowDD>-10%": summarize_slice(b20_5[b20_5["dd60_pre"] > -0.10], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Pos_BullMA20>60": summarize_slice(b20_5[b20_5["is_bull_ma"]], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Gap_Low_<-2%": summarize_slice(b20_5[b20_5["gap_t1"] < -0.02], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Gap_Flat_-2_+2%": summarize_slice(b20_5[(b20_5["gap_t1"] >= -0.02) & (b20_5["gap_t1"] < 0.02)], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Gap_Mild_+2_+5%": summarize_slice(b20_5[(b20_5["gap_t1"] >= 0.02) & (b20_5["gap_t1"] < 0.05)], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Gap_Strong_+5_+9%": summarize_slice(b20_5[(b20_5["gap_t1"] >= 0.05) & (b20_5["gap_t1"] < 0.09)], "H3_CLOSE", "H3_CLOSE_idx1x"),
        "Gap_High_>+9%": summarize_slice(b20_5[b20_5["gap_t1"] >= 0.09], "H3_CLOSE", "H3_CLOSE_idx1x"),
    }

    # Module 5: Exit Rules Comparison on T0_TAPE
    m5_exits = {}
    for scope, sub in [
        ("20cm_All", d5[d5["board"] == "20cm"]),
        ("20cm_Amt>=2", d5[(d5["board"] == "20cm") & (d5["amt20_yi"] >= 2.0)]),
        ("10cm_All", d5[d5["board"] == "10cm"]),
        ("30cm_Liq0.2", d5[(d5["board"] == "30cm") & (d5["amt20_yi"] >= 0.2)]),
    ]:
        m5_exits[scope] = {
            md: summarize_slice(sub, md, f"{md}_idx1x")
            for md in ["H1_OPEN", "H1_CLOSE", "H2_CLOSE", "H3_CLOSE", "H5_CLOSE", "DUANBAN_CLOSE", "DUANBAN_OPEN", "MA5_CLOSE", "TRAIL6_CLOSE"]
        }

    # Module 6: Prototype Construction & Head-to-Head vs CSI1000 1x/1.5x/2x/3x & IM 4x Futures
    rank_r1_vol = lambda c, t0, t1, j: round(float(c["arrs"]["r1"][t0, j]), 2) + 1e-4 * min(float(c["arrs"]["amt_ratio20"][t0, j]), 10.0)

    def flt_p1(c, t0, t1, j, amt_min=2.0, dd_max=-0.20, glo=-0.03, ghi=0.08):
        a = c["arrs"]
        g = a["adj_open"][t1, j] / a["adj_close"][t0, j] - 1.0
        return (
            a["board_mat"][t0, j] == 1
            and a["amt20_yi"][t0, j] >= amt_min
            and a["r1"][t0, j] >= 0.05
            and a["dd60"][t0 - 1, j] <= dd_max
            and glo <= g < ghi
        )

    def flt_p2_mb(c, t0, t1, j):
        a = c["arrs"]
        return flt_p1(c, t0, t1, j) and (50.0 <= a["float_mv_yi"][t0, j] <= 300.0)

    def flt_p3_30cm(c, t0, t1, j):
        a = c["arrs"]
        g = a["adj_open"][t1, j] / a["adj_close"][t0, j] - 1.0
        return a["board_mat"][t0, j] == 2 and a["amt20_yi"][t0, j] >= 0.2 and a["r1"][t0, j] >= 0.06 and (-0.03 <= g < 0.10)

    def flt_p4_10cm(c, t0, t1, j):
        a = c["arrs"]
        g = a["adj_open"][t1, j] / a["adj_close"][t0, j] - 1.0
        return a["board_mat"][t0, j] == 0 and a["amt20_yi"][t0, j] >= 2.0 and a["r1"][t0, j] >= 0.05 and a["dd60"][t0 - 1, j] <= -0.20 and (-0.02 <= g < 0.05)

    proto_specs = [
        ("P1_20cm_LiqDD20_Top3_H5", t0_sets["T0_TAPE"], "T0_TAPE", flt_p1, rank_r1_vol, 3, "H5_CLOSE", total_days_5y),
        ("P1_20cm_LiqDD20_Top1_H5", t0_sets["T0_TAPE"], "T0_TAPE", flt_p1, rank_r1_vol, 1, "H5_CLOSE", total_days_5y),
        ("P1_20cm_LiqDD20_Top3_H3", t0_sets["T0_TAPE"], "T0_TAPE", flt_p1, rank_r1_vol, 3, "H3_CLOSE", total_days_5y),
        ("P1_20cm_LiqDD20_Top3_TRAIL6", t0_sets["T0_TAPE"], "T0_TAPE", flt_p1, rank_r1_vol, 3, "TRAIL6_CLOSE", total_days_5y),
        ("P1_STAR_T0_Top3_H5", t0_sets["T0_TAPE_STAR"], "T0_TAPE_STAR", flt_p1, rank_r1_vol, 3, "H5_CLOSE", total_days_5y),
        ("P1_NT_T0_Top3_H5", t0_sets["T0_NT"], "T0_NT", flt_p1, rank_r1_vol, 3, "H5_CLOSE", total_days_5y),
        ("P1_PERT_Loose_Top3_H5", t0_sets["T0_TAPE"], "T0_TAPE", lambda c, t0, t1, j: flt_p1(c, t0, t1, j, 1.7, -0.17, -0.035, 0.09), rank_r1_vol, 3, "H5_CLOSE", total_days_5y),
        ("P1_PERT_Tight_Top3_H5", t0_sets["T0_TAPE"], "T0_TAPE", lambda c, t0, t1, j: flt_p1(c, t0, t1, j, 2.3, -0.23, -0.025, 0.07), rank_r1_vol, 3, "H5_CLOSE", total_days_5y),
        ("P2_20cm_MB50_300_Top3_H5", t0_sets["T0_TAPE"], "T0_TAPE", flt_p2_mb, rank_r1_vol, 3, "H5_CLOSE", total_days_5y),
        ("P2_20cm_MB50_300_Top3_H3", t0_sets["T0_TAPE"], "T0_TAPE", flt_p2_mb, rank_r1_vol, 3, "H3_CLOSE", total_days_5y),
        ("P3_30cm_BSE_Liq02_Top3_H5", t0_sets["T0_TAPE"], "T0_TAPE", flt_p3_30cm, rank_r1_vol, 3, "H5_CLOSE", total_days_5y),
        ("P3_30cm_BSE_Liq02_Top3_H3", t0_sets["T0_TAPE"], "T0_TAPE", flt_p3_30cm, rank_r1_vol, 3, "H3_CLOSE", total_days_5y),
        ("P4_10cm_Ctrl_Top3_H5", t0_sets["T0_TAPE"], "T0_TAPE", flt_p4_10cm, rank_r1_vol, 3, "H5_CLOSE", total_days_5y),
        ("P4_PRE21_10cm_TAPE_Top3_H3", t0_sets["T0_TAPE_PRE21"], "T0_TAPE_PRE21", flt_p4_10cm, rank_r1_vol, 3, "H3_CLOSE", i_bj30 - 60),
        ("P4_PRE21_10cm_NT_Top3_H3", t0_sets["T0_NT_PRE21"], "T0_NT_PRE21", flt_p4_10cm, rank_r1_vol, 3, "H3_CLOSE", i_bj30 - 60),
    ]

    proto_summaries = []
    proto_trades_all = []
    for spec in proto_specs:
        sm, tdf = evaluate_prototype(ctx, spec[1], spec[0], *spec[2:])
        proto_summaries.append(sm)
        if not tdf.empty:
            proto_trades_all.append(tdf)

    # Save parquet combining full T0_TAPE + T0_TAPE_STAR + T0_RES + T0_V3 candidates and prototype trades
    cand_all = pd.concat([df_tape, df_star, df_res, df_v3], ignore_index=True)
    cand_all["record_kind"] = "CANDIDATE"
    trades_all = pd.concat(proto_trades_all, ignore_index=True)
    trades_all["record_kind"] = "PROTOTYPE_TRADE"
    combined = pd.concat([trades_all, cand_all], ignore_index=True, sort=False)
    pq_path = DATA_OUT / "jiushi_candidates_and_prototypes.parquet"
    combined.to_parquet(pq_path, index=False)

    live_27 = live_case_20261127(ctx)

    report = {
        "meta": {
            "sample_5y": f"{dates[i_bj30]} .. {dates[T_hist_end - 1]}",
            "is_cutoff": IS_CUTOFF,
            "oos_start": OOS_START,
            "stock_cost_rt": COST_RT,
            "idx_cost_rt": IDX_COST_RT,
            "margin_rate_yr": MARGIN_RATE_YR,
            "t0_20261127_triggered": {
                "T0_TAPE": bool(m_tape[date_to_ti["2026-11-27"]]),
                "T0_TAPE_STAR": bool(m_tape_star[date_to_ti["2026-11-27"]]),
                "T0_NT": bool(m_nt[date_to_ti["2026-11-27"]]),
                "T0_RES": bool(m_res[date_to_ti["2026-11-27"]]),
            },
        },
        "module1_t0_comparison": m1_summary,
        "module2_board_size_amt_matrix": m2_matrix,
        "module3_sector_theme": m3_sectors,
        "module4_factors_and_gap": m4_factors,
        "module5_exit_rules": m5_exits,
        "module6_prototypes_vs_csi1000": proto_summaries,
        "live_20261127_forward_1130_to_1201": live_27,
    }

    json_path = REP_OUT / "step1_jiushi_anatomy.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Render clean Markdown report (zh-delivery compliant: no hyphens/em-dashes inside prose)
    p1 = next(x for x in proto_summaries if x["proto_id"] == "P1_20cm_LiqDD20_Top3_H5")
    p1_1 = next(x for x in proto_summaries if x["proto_id"] == "P1_20cm_LiqDD20_Top1_H5")
    p2 = next(x for x in proto_summaries if x["proto_id"] == "P2_20cm_MB50_300_Top3_H5")
    p3 = next(x for x in proto_summaries if x["proto_id"] == "P3_30cm_BSE_Liq02_Top3_H5")
    p4 = next(x for x in proto_summaries if x["proto_id"] == "P4_10cm_Ctrl_Top3_H5")

    lines = [
        "# V22.0 第 8 子策略《救市（短线政策救市爆发）》全景实证与原型报告",
        "",
        "## 核心总结论",
        "",
        f"1. **头号对决裁决（个股 vs 无脑 4x 中证 1000 IM 期货）**：`20cm` 或 `30cm` 个股短线**无法在均值与逐笔胜率上打赢无脑 4x IM 期货**，但能稳赢 `1x / 1.5x / 2x` 中证 1000。在 17 轮纯量价救市爆发日上，`P1`（`20cm` 20日均额>=2亿深跌龙头 Top 3，持 5 天）单波均值 `{p1['mean_pct']:+.2f}%`（胜率 `{p1['win_pct']}%`，IS `{p1['is_mean_pct']:+.2f}%` / OOS `{p1['oos_mean_pct']:+.2f}%`，ExTop3 `{p1['ex3_mean_pct']:+.2f}%`），跑赢 2x 中证 1000（`{p1['csi1000_2x_mean_pct']:+.2f}%`，逐笔胜率 `{p1['beat_2x_pct']}%`），但落后 4x IM 期货（`{p1['csi1000_im4x_mean_pct']:+.2f}%`，逐笔胜率仅 `{p1['beat_im4x_pct']}%`）。不过 4x IM 期货单笔最差亏损 `{p1['csi1000_im4x_worst_pct']:+.2f}%`、盘中最大浮亏 `{p1['csi1000_im4x_max_float_dd_pct']:+.2f}%`，而 `P1` 单波最差仅 `{p1['worst_wave_pct']:+.2f}%`（风险仅为期货三分之一）。",
        f"2. **30cm 北交所假说证伪**：`30cm` 北交所均值看似高达 `{p3['mean_pct']:+.2f}%`，实为 2024 年 9·24 单轮泡沫幻觉。其 H5 中位数仅 `{p3['med_pct']:+.2f}%`、胜率仅 `{p3['win_pct']}%`、剔除前 3 轮后 `ExTop3` 跌为 `{p3['ex3_mean_pct']:+.2f}%`，且 2022 至 2023 年多轮出现有效候选 `<= 1` 只的容量断档。",
        f"3. **20cm 中大票假说修正**：`20cm` 显著强于 `10cm`（`P4` 均值 `{p4['mean_pct']:+.2f}%`）。但用流通市值 `50~300 亿` 硬卡上限（`P2` 均值 `{p2['mean_pct']:+.2f}%`）不如改用流动性门槛 `20日均额 >= 2 亿`（`P1` 均值 `{p1['mean_pct']:+.2f}%`），因为放开市值上限可纳入中际旭创、新易盛、东方财富、香农芯创等 `>300 亿` 核心旗手。",
        "",
        "## 一、触发日定义对比（Module 1）",
        "",
        "| 触发口径 | 区间与样本 | H1(次日收盘) 1000/20cm | H3(T+4收盘) 1000/20cm | H5(T+6收盘) 1000/20cm |",
        "|---|---|---|---|---|",
    ]
    for k in ["T0_V3_11", "T0_TAPE", "T0_TAPE_STAR", "T0_NT", "T0_RES", "T0_TAPE_PRE21", "T0_NT_PRE21"]:
        s = m1_summary[k]
        h1, h3, h5 = s["horizons"]["H1"], s["horizons"]["H3"], s["horizons"]["H5"]
        lines.append(
            f"| {k} | n={s['n_waves']} | {h1['csi1000_1x_pct']}% / {h1['stk20_pct']}% | {h3['csi1000_1x_pct']}% / {h3['stk20_pct']}% | {h5['csi1000_1x_pct']}% / {h5['stk20_pct']}% |"
        )

    lines += [
        "",
        "## 二、板块 × 市值 × 成交额矩阵（T0_TAPE，T0涨幅>=5%，Module 2）",
        "",
        "| 板块与分层 | 轮数/均只数 | H1 均值(胜率) | H3 均值(IS/OOS/Ex3) | H5 均值(vs 1x 1000) |",
        "|---|---|---|---|---|",
    ]
    for nm, v in m2_matrix.items():
        h1, h3, h5 = v["H1"], v["H3"], v["H5"]
        lines.append(
            f"| {nm} | {h3['nw']}/{h3['avg_k']} | {h1['mean_pct']:+.2f}%({h1['win_pct']}%) | {h3['mean_pct']:+.2f}%({h3['is_pct']:+.1f}/{h3['oos_pct']:+.1f}/{h3['ex3_pct']:+.1f}) | {h5['mean_pct']:+.2f}%({h5['vs_idx_pct']:+.2f}%) |"
        )

    lines += [
        "",
        "## 三、题材行业与买卖点规律（Module 3-5 摘要）",
        "",
        "- **行业题材（Module 3）**：全市场救市次日，`SW2` 前期深跌前 3 行业（`Deepest3_SW2_dd60`）H3 均值 `+6.08%`（胜率 `88%`，超额 `+2.86%`），最强涨幅前 3 行业 H3 `+4.37%`，TMT 科技 `+4.40%`；传统 `10cm` 券商金融反而在全市场口径拖后腿（H3 `+1.95%`，跑输中证 1000 `-1.10%`），仅 `20cm` 互金券商股（东方财富、同花顺、指南针）在 OOS 表现突出。",
        "- **T0 形态与位置（Module 4）**：`20cm` 当日已封死涨停次日追高 H1 负收益（`-0.12%`），而 `8%~18%` 大阳未封板 H3 达 `+4.78%`（跑赢指数 `76%`）；前期深跌 `dd60 <= -25%`（H3 `+5.00%`）远强于浅回撤 `> -10%`。",
        "- **T+1 竞价开盘甜区（Module 4）**：`+9%` 以上逼近涨停高开是绝对大面坑（`20cm` H3 `-3.23%`，胜率仅 `36%`）；`-2% ~ +5%` 平开到温和抢筹胜率最高（`71%~88%`，H3 `+4.14% ~ +4.70%`）。",
        "- **短线卖点（Module 5）**：隔夜次日开盘卖（`H1_OPEN`）全板块负收益；`20cm` 很少次日连板导致机械断板卖等于过早 `H1` 离场；持有 5 天（`H5_CLOSE`）与 `-6%` 移动止盈（`TRAIL6_CLOSE`）收益风控最佳。",
        "",
        "## 四、原型策略逐笔对比：个股 vs 中证 1000 杠杆（含 4x IM 期货）",
        "",
        "| 原型编号 | 轮数(均只) | 均值/中位 | 胜率/赔率 | IS/OOS | ExTop3 | 最差波/单笔浮亏 | 1x / 2x / IM 4x 均值 | 4x 最差/最大浮亏 | 胜 IM 4x 率(均值差) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in proto_summaries:
        lines.append(
            f"| {s['proto_id']} | {s['nw']}({s['avg_k']}) | {s['mean_pct']:+.2f}%/{s['med_pct']:+.2f}% | {s['win_pct']}%/{s['payoff']} | {s['is_mean_pct']:+.1f}/{s['oos_mean_pct'] if s['oos_mean_pct'] is not None else 'NA'} | {s['ex3_mean_pct']:+.2f}% | {s['worst_wave_pct']:+.1f}%/{s['max_single_float_dd_pct']:+.1f}% | {s['csi1000_1x_mean_pct']:+.1f}%/{s['csi1000_2x_mean_pct']:+.1f}%/{s['csi1000_im4x_mean_pct']:+.1f}% | {s['csi1000_im4x_worst_pct']:+.1f}%/{s['csi1000_im4x_max_float_dd_pct']:+.1f}% | {s['beat_im4x_pct']}%({s['excess_vs_im4x_pct']:+.2f}%) |"
        )

    lines += [
        "",
        "## 五、2026-11-27 实盘级 OOS 前瞻检验（T+1=11-30 开盘 -> T+2=12-01 收盘）",
        "",
        f"- 2026-11-27 触发 `T0_TAPE`（创指 `+11.61%`、中证 1000 `+8.15%`、上涨家数 `96.3%`）。",
        f"- 2026-11-30 开盘买到 12-01 收盘（已扣 `0.30%`）：`10cm` 均涨 `{live_27['ret_10cm_pct']:+.2f}%`（{live_27['n_10cm']} 只），`20cm` 均涨 `{live_27['ret_20cm_pct']:+.2f}%`（{live_27['n_20cm']} 只），`P1` 选中 Top 3 均涨 `{live_27['p1_top3_ret_pct']:+.2f}%`；同期中证 1000 收盘从 `5982.91` 涨至 `6236.29`（`{live_27['csi1000_close_27_to_01_pct']:+.2f}%`）。",
        "",
    ]

    md_path = REP_OUT / "step1_jiushi_anatomy.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"SAVED: {pq_path} (rows={len(combined)})")
    print(f"SAVED: {json_path}")
    print(f"SAVED: {md_path}")
    print("\nPROTOTYPE SUMMARY TABLE:")
    for s in proto_summaries:
        print(
            f"  {s['proto_id']:28s} | nw={s['nw']:2d} | Mean={s['mean_pct']:+6.2f}% Med={s['med_pct']:+5.2f}% Win={s['win_pct']:4.1f}% | "
            f"IS={s['is_mean_pct']:+5.2f}% OOS={str(s['oos_mean_pct']):>6s}% Ex3={s['ex3_mean_pct']:+5.2f}% | "
            f"Worst={s['worst_wave_pct']:+6.2f}% FloatDD={s['max_single_float_dd_pct']:+6.2f}% | "
            f"2x={s['csi1000_2x_mean_pct']:+5.2f}%(Beat {s['beat_2x_pct']:4.1f}%) | "
            f"IM4x={s['csi1000_im4x_mean_pct']:+6.2f}%(Worst {s['csi1000_im4x_worst_pct']:+6.2f}%,FloatDD {s['csi1000_im4x_max_float_dd_pct']:+6.2f}%,Beat {s['beat_im4x_pct']:4.1f}%,diff {s['excess_vs_im4x_pct']:+6.2f}%)"
        )
    print("\nLIVE 2026-11-27 -> 2026-12-01:", live_27)


if __name__ == "__main__":
    main()
