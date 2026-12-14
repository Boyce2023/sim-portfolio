#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_attach_pit_sources_and_exits.py — Attach strict-PIT exits, LHB seats, ZSXQ, TGB, WaveElo, AW, SW2, and 5m coverage."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
sys.path.insert(0, str(SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb"))
import _common_26h2 as c26  # noqa: E402
import _cb_common as cbc  # noqa: E402


def _compute_rst_map_fast(sfc_sub: pd.DataFrame, cal: list[str], idx_maps: dict) -> dict[str, tuple[list[str], list[str]]]:
    """Compute causal 10d100 / 30d200 reset dates without wasting time on sp10/sp30."""
    d2i = {d: i for i, d in enumerate(cal)}
    bms = {"60": idx_maps["sh000002"], "00": idx_maps["sz399107"], "30": idx_maps["sz399102"], "68": idx_maps["sh000688"]}
    imaps = {k: [float(bms[k].get(d, 0.0)) for d in cal] for k in bms}
    rst_map: dict[str, tuple[list[str], list[str]]] = {}
    for c6, grp in sfc_sub.sort_values(["code6", "date"], kind="mergesort").groupby("code6", sort=False):
        c6s = str(c6).zfill(6)
        p2 = c6s[:2]
        if p2 not in imaps:
            continue
        dts = grp["date"].tolist()
        ac = grp["adj_close"].fillna(0.0).to_numpy(float)
        ld = grp["listed_days"].fillna(0.0).to_numpy(float)
        mi = [d2i.get(d, -1) for d in dts]
        imap_arr = imaps[p2]
        n = len(dts)
        chain = [1.0] * n
        for t in range(1, n):
            if mi[t] > 0 and mi[t - 1] >= 0:
                vc, vp = imap_arr[mi[t]], imap_arr[mi[t] - 1]
                chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]
            else:
                chain[t] = chain[t - 1]
        f10 = f30 = 0
        t10_dts, t30_dts = [], []
        for t in range(1, n):
            at = ac[t]
            if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
                f10 = f30 = t
                continue
            if mi[t] - mi[t - 1] > 1:
                if t - 1 > f10: f10 = t - 1
                if t - 1 > f30: f30 = t - 1
            ct = chain[t]
            lo10 = max(f10, t - 10)
            if lo10 <= t - 1 and at >= 1.45 * float(np.min(ac[lo10:t])):
                if max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo10, t)) >= 100.0:
                    f10 = t
                    t10_dts.append(dts[t])
            lo30 = max(f30, t - 30)
            if lo30 <= t - 1 and at >= 2.25 * float(np.min(ac[lo30:t])):
                if max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo30, t)) >= 200.0:
                    f30 = t
                    t30_dts.append(dts[t])
        rst_map[c6s] = (t10_dts, t30_dts)
    return rst_map


def compute_exits_for_univ(univ: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """Compute strictly causal multi-exit returns (gross + MTM + HS300 hold ret) for every universe row."""
    t0 = time.time()
    ucodes = set(univ["code6"].unique())
    sfc_sub = pq.read_table(
        c26.SFC_PQ,
        columns=["date", "code6", "mkt", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi", "listed_days"],
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-09-01")],
    ).to_pandas()
    sfc_sub["date"] = sfc_sub["date"].astype(str).str[:10]
    sfc_sub["code6"] = sfc_sub["code6"].astype(str).str.zfill(6)
    sfc_sub = sfc_sub[sfc_sub["code6"].isin(ucodes)].sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    # Fast causal abn reset dates for 93% TP (skip unneeded non-trigger sp10/sp30 inner loops -> <3s!)
    rst_map = _compute_rst_map_fast(sfc_sub, ctx["cal"], ctx["idx_maps"])

    stk = {}
    for c6, g in sfc_sub.groupby("code6", sort=False):
        dts = g["date"].tolist()
        ac = g["adj_close"].to_numpy(float)
        ma5 = pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float)
        stk[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "mkt": str(g["mkt"].iloc[-1]),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": g["close"].to_numpy(float), "pre_close": g["pre_close"].to_numpy(float),
            "adj_c": ac, "qfs": g["qfq_factor"].to_numpy(float), "ma5": ma5,
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }
    return _run_exit_loop(univ, stk, rst_map, ctx, t0)


def _sim_fixed_close(s: dict, b0: int, hold_days: int, at_open: bool = False) -> tuple[float, str]:
    """Gross return from T0 open (or close if hold_days==0?) to T+hold_days close/open, with DT deferral."""
    n = len(s["dates"])
    qf0 = float(s["qfs"][b0]) if float(s["qfs"][b0]) > 0 else 1.0
    buy_adj = float(s["open"][b0]) / qf0
    if buy_adj <= 0 or not np.isfinite(buy_adj) or b0 + 1 >= n:
        return np.nan, ""
    k = min(b0 + hold_days, n - 1)
    if at_open:
        while k < n - 1 and bool(s["is_yz"][k] and s["is_dt"][k]):
            k += 1
        ex_px = float(s["open"][k])
    else:
        if bool(s["is_dt"][k]) and k < n - 1:
            k += 1
            while k < n - 1 and bool(s["is_yz"][k] and s["is_dt"][k]):
                k += 1
            ex_px = float(s["open"][k])
        else:
            ex_px = float(s["close"][k])
    qfe = float(s["qfs"][k]) if float(s["qfs"][k]) > 0 else 1.0
    return float((ex_px / qfe) / buy_adj - 1.0), str(s["dates"][k])[:10]


def _sim_ma5_or_trail(s: dict, b0: int, mode: str = "ma5", max_hold: int = 8) -> tuple[float, str]:
    """Hold from T0 open until close < MA5 (from T+1+) or trailing stop (-6% from peak close), with DT defer."""
    n = len(s["dates"])
    qf0 = float(s["qfs"][b0]) if float(s["qfs"][b0]) > 0 else 1.0
    buy_adj = float(s["open"][b0]) / qf0
    if buy_adj <= 0 or not np.isfinite(buy_adj) or b0 + 1 >= n:
        return np.nan, ""
    pk_adj = max(buy_adj, float(s["adj_c"][b0]))
    ex_k = min(b0 + max_hold, n - 1)
    for k in range(b0 + 1, min(b0 + max_hold + 1, n)):
        ac_k = float(s["adj_c"][k])
        if ac_k > pk_adj:
            pk_adj = ac_k
        if k == n - 1 or (k - b0) >= max_hold:
            ex_k = k
            break
        if bool(s["is_zt"][k]):
            continue
        if mode == "ma5":
            m5 = float(s["ma5"][k])
            if np.isfinite(m5) and ac_k < m5 * 0.998:
                ex_k = k
                break
        elif mode == "trail":
            if (ac_k / buy_adj - 1.0 <= -0.055) or (ac_k / pk_adj - 1.0 <= -0.065):
                ex_k = k
                break
    if bool(s["is_dt"][ex_k]) and ex_k < n - 1:
        kd = ex_k + 1
        while kd < n - 1 and bool(s["is_yz"][kd] and s["is_dt"][kd]):
            kd += 1
        ex_k, ex_px = kd, float(s["open"][kd])
    else:
        ex_px = float(s["close"][ex_k])
    qfe = float(s["qfs"][ex_k]) if float(s["qfs"][ex_k]) > 0 else 1.0
    return float((ex_px / qfe) / buy_adj - 1.0), str(s["dates"][ex_k])[:10]


def _sim_tail_t1c(s: dict, b0: int) -> tuple[float, str]:
    """Buy T0 close (only if not sealed limit-up/down), ride ZT chain up to 5d, DT defer."""
    n = len(s["dates"])
    if b0 + 1 >= n or bool(s["is_zt"][b0]) or bool(s["is_dt"][b0]):
        return np.nan, ""
    buy_adj = float(s["adj_c"][b0])
    if buy_adj <= 0 or not np.isfinite(buy_adj):
        return np.nan, ""
    k = b0 + 1
    while k < n - 1 and (k - b0) < 5 and bool(s["is_zt"][k]) and (not bool(s["is_dt"][k])):
        k += 1
    if bool(s["is_dt"][k]) and k < n - 1:
        kd = k + 1
        while kd < n - 1 and bool(s["is_yz"][kd] and s["is_dt"][kd]):
            kd += 1
        ex_k, ex_px = kd, float(s["open"][kd])
    else:
        ex_k, ex_px = k, float(s["close"][k])
    qfe = float(s["qfs"][ex_k]) if float(s["qfs"][ex_k]) > 0 else 1.0
    return float((ex_px / qfe) / buy_adj - 1.0), str(s["dates"][ex_k])[:10]


def _run_exit_loop(univ: pd.DataFrame, stk: dict, rst_map: dict, ctx: dict, t0: float) -> pd.DataFrame:
    n = len(univ)
    out = {
        "g_t1o": np.full(n, np.nan), "ed_t1o": [""] * n,
        "g_t1c": np.full(n, np.nan), "ed_t1c": [""] * n,
        "g_t2c": np.full(n, np.nan), "ed_t2c": [""] * n,
        "g_t3c": np.full(n, np.nan), "ed_t3c": [""] * n,
        "g_t5c": np.full(n, np.nan), "ed_t5c": [""] * n,
        "g_zt93": np.full(n, np.nan), "ed_zt93": [""] * n, "eh_zt93": np.full(n, 1500, dtype=np.int16),
        "g_ma5": np.full(n, np.nan), "ed_ma5": [""] * n,
        "g_trail": np.full(n, np.nan), "ed_trail": [""] * n,
        "g_tail": np.full(n, np.nan), "ed_tail": [""] * n,
        "hs_t1c": np.full(n, 0.0), "hs_t3c": np.full(n, 0.0), "hs_zt93": np.full(n, 0.0),
    }
    bms = {"60": ctx["idx_maps"]["sh000002"], "00": ctx["idx_maps"]["sz399107"], "30": ctx["idx_maps"]["sz399102"], "68": ctx["idx_maps"]["sh000688"]}
    c300 = ctx["idx_maps"]["sh000300"]

    for i, r in enumerate(univ.itertuples(index=False)):
        c6, bd = str(r.code6), str(r.date)
        s = stk.get(c6)
        if s is None:
            continue
        b0 = s["d2i"].get(bd)
        if b0 is None or b0 + 1 >= len(s["dates"]):
            continue
        out["g_t1o"][i], out["ed_t1o"][i] = _sim_fixed_close(s, b0, 1, at_open=True)
        out["g_t1c"][i], out["ed_t1c"][i] = _sim_fixed_close(s, b0, 1, at_open=False)
        out["g_t2c"][i], out["ed_t2c"][i] = _sim_fixed_close(s, b0, 2, at_open=False)
        out["g_t3c"][i], out["ed_t3c"][i] = _sim_fixed_close(s, b0, 3, at_open=False)
        out["g_t5c"][i], out["ed_t5c"][i] = _sim_fixed_close(s, b0, 5, at_open=False)
        out["g_ma5"][i], out["ed_ma5"][i] = _sim_ma5_or_trail(s, b0, mode="ma5", max_hold=8)
        out["g_trail"][i], out["ed_trail"][i] = _sim_ma5_or_trail(s, b0, mode="trail", max_hold=8)
        out["g_tail"][i], out["ed_tail"][i] = _sim_tail_t1c(s, b0)

        t10, t30 = rst_map.get(c6, ([], []))
        idx_m = bms.get(c6[:2], c300)
        ex93 = c26.sim_zt_ride_93(
            s["dates"], s["open"], s["high"], s["close"], s["adj_c"], s["qfs"],
            s["is_zt"], s["is_dt"], s["is_yz"], b0, c6, idx_m, t10, t30, fee_rt=0.0, max_hold=8,
        )
        if ex93.get("ok"):
            out["g_zt93"][i] = float(ex93["net_ret"])
            out["ed_zt93"][i] = str(ex93["exit_date"])
            out["eh_zt93"][i] = int(ex93["exit_hhmm"])
        sig_d = str(r.t1_date)
        out["hs_t1c"][i] = c26.calc_hs_hold_ret(sig_d, out["ed_t1c"][i], c300) if out["ed_t1c"][i] else 0.0
        out["hs_t3c"][i] = c26.calc_hs_hold_ret(sig_d, out["ed_t3c"][i], c300) if out["ed_t3c"][i] else 0.0
        out["hs_zt93"][i] = c26.calc_hs_hold_ret(sig_d, out["ed_zt93"][i], c300) if out["ed_zt93"][i] else 0.0

    for k, v in out.items():
        univ[k] = v
    print(f"[02] Computed multi-exits for {n:,} rows in {time.time()-t0:.1f}s")
    return univ


def attach_lhb_seats(univ: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """Strictly PIT LHB seat features attached on t1_date (known after T-1 close, usable T0 09:25+)."""
    t0 = time.time()
    lb = pq.read_table(SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet").to_pandas()
    ls = pq.read_table(SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet").to_pandas()
    raw = pd.concat([lb, ls], ignore_index=True)
    raw["date"] = raw["TRADE_DATE"].astype(str).str[:10]
    raw["code6"] = raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    raw["dept_code"] = raw["OPERATEDEPT_CODE"].astype(str).str.strip()
    raw["dept_name"] = raw["OPERATEDEPT_NAME"].astype(str).str.strip()
    raw["exp_str"] = raw["EXPLANATION"].astype(str)

    cat_names = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "沪股通投资者", "机构", "沪股通", "深股通", "投资者分类"}
    raw = raw[(raw["date"] >= "2021-09-01") & (~raw["dept_name"].isin(cat_names)) & (~raw["exp_str"].str.contains("严重异常期间", na=False))].copy()
    ucodes = set(univ["code6"].unique())
    raw = raw[raw["code6"].isin(ucodes)].copy()
    for c in ("BUY", "SELL", "NET"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0.0)
    raw["is_3d"] = raw["exp_str"].str.contains("连续|三个交易日|3个交易日", na=False)
    raw = raw.drop_duplicates(subset=["date", "code6", "TRADE_ID", "dept_code", "BUY", "SELL"]).copy()
    raw["abs_net"] = raw["NET"].abs()
    raw = raw.sort_values(["date", "code6", "dept_code", "is_3d", "BUY", "abs_net"], ascending=[True, True, True, True, False, False])
    canon = raw.drop_duplicates(subset=["date", "code6", "dept_code"], keep="first").copy()

    dn = canon["dept_name"]
    canon["is_lasa"] = dn.str.contains("拉萨|山南|昌都", na=False)
    canon["is_inst"] = dn == "机构专用"
    canon["is_north"] = dn.isin(["深股通专用", "沪股通专用"])
    canon["is_zydl"] = canon["dept_code"] == "10026937"
    canon["is_quant"] = dn.str.contains("华鑫|中金|瑞银|高盛|摩根|股份有限公司总部|上海分公司|浙江互联网|西安西大街|南京分公司", na=False)
    canon["is_famous_yz"] = canon["is_zydl"] | (
        (~canon["is_lasa"]) & (~canon["is_inst"]) & (~canon["is_north"]) & (~canon["is_quant"])
        & dn.str.contains("江苏路|桑田路|知春路|五星路|庆春路|香蜜湖|太华路|成章路|中山东路|安贞门|清凉门|寺右新马路|宁波分公司|财神殿|上塘路|呼家楼|章盟主|陈小群|六一|作手新一|方新侠|益田路|龙井路|绍兴延安", na=False)
    )
    canon["is_yz_all"] = (~canon["is_lasa"]) & (~canon["is_inst"]) & (~canon["is_north"]) & (~canon["is_quant"])

    cal_idx = {d: i for i, d in enumerate(ctx["cal"])}
    canon["d_idx"] = canon["date"].map(cal_idx).fillna(-999).astype(int)

    # Build per (date, code6) strict T-1 LHB summary & 15-day repeat/reentry features
    lhb_feat = {}
    for c6, g in canon.groupby("code6", sort=False):
        g = g.sort_values("d_idx")
        # Group by trading day
        day_rows = {}
        for di, dg in g.groupby("d_idx", sort=True):
            if di < 0:
                continue
            dt_s = str(dg["date"].iloc[0])
            zydl_b = float(dg.loc[dg["is_zydl"], "BUY"].sum()) / 1e4
            zydl_s = float(dg.loc[dg["is_zydl"], "SELL"].sum()) / 1e4
            zydl_n = float(dg.loc[dg["is_zydl"], "NET"].sum()) / 1e4
            fyz_n = float(dg.loc[dg["is_famous_yz"], "NET"].sum()) / 1e4
            fyz_cnt = int(dg.loc[dg["is_famous_yz"] & (dg["BUY"] >= 1e7), "dept_code"].nunique())
            yz_n = float(dg.loc[dg["is_yz_all"], "NET"].sum()) / 1e4
            tot_b = float(dg["BUY"].sum()) / 1e4
            lasa_b = float(dg.loc[dg["is_lasa"], "BUY"].sum()) / 1e4
            seats_buy = set(dg.loc[dg["is_yz_all"] & (dg["BUY"] >= 1e7), "dept_code"])
            seats_any = set(dg.loc[dg["is_yz_all"], "dept_code"])
            day_rows[di] = (dt_s, zydl_b, zydl_s, zydl_n, fyz_n, fyz_cnt, yz_n, tot_b, lasa_b, seats_buy, seats_any)

        dis = sorted(day_rows.keys())
        for pos, di in enumerate(dis):
            dt_s, zydl_b, zydl_s, zydl_n, fyz_n, fyz_cnt, yz_n, tot_b, lasa_b, seats_buy, seats_any = day_rows[di]
            # Look back strictly [di-15, di-1]
            prev_seats_any = defaultdict(int)
            prev_zydl_days = 0
            prev_zydl_buy_days = 0
            prev_yz_days = 0
            for pj in range(max(0, pos - 15), pos):
                pdi = dis[pj]
                if di - pdi <= 15:
                    prev_yz_days += 1
                    pr = day_rows[pdi]
                    if pr[1] > 0 or pr[2] > 0:
                        prev_zydl_days += 1
                    if pr[1] > 500:
                        prev_zydl_buy_days += 1
                    for sc in pr[10]:
                        prev_seats_any[sc] += 1
            reentry_cnt = sum(1 for sc in seats_buy if prev_seats_any.get(sc, 0) >= 1)
            repeat_15d = sum(1 for sc, cnt in prev_seats_any.items() if cnt >= 2) + (1 if any(sc in prev_seats_any for sc in seats_any) else 0)
            zydl_reentry = int(zydl_b > 500 and prev_zydl_days >= 1)
            lhb_feat[(dt_s, c6)] = (
                zydl_b, zydl_s, zydl_n, prev_zydl_days, zydl_reentry,
                fyz_n, fyz_cnt, yz_n, tot_b, (lasa_b / tot_b * 100.0 if tot_b > 0 else np.nan),
                reentry_cnt, repeat_15d, prev_yz_days,
            )

    n = len(univ)
    arrs = {k: np.full(n, np.nan) for k in (
        "t1_zydl_buy_w", "t1_zydl_sell_w", "t1_zydl_net_w", "t1_zydl_prev15_cnt", "t1_zydl_reentry",
        "t1_fyz_net_w", "t1_fyz_cnt", "t1_yz_all_net_w", "t1_lhb_tot_buy_w", "t1_lhb_lasa_pct_calc",
        "t1_yz_reentry_cnt", "t1_yz_repeat15_cnt", "t1_lhb_prev15_days",
    )}
    keys = list(arrs.keys())
    for i, (d, c) in enumerate(zip(univ["t1_date"], univ["code6"])):
        v = lhb_feat.get((str(d), str(c)))
        if v is not None:
            for j, k in enumerate(keys):
                arrs[k][i] = v[j]
    for k, v in arrs.items():
        univ[k] = v
    print(f"[02] Attached LHB seat features in {time.time()-t0:.1f}s")
    return univ


def attach_extra_pit(univ: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly PIT ZSXQ, TGB, WaveElo, AntiWhitehorse, SW2 MR, and 5m availability flag."""
    t0 = time.time()
    # 1. ZSXQ (strictly >= 2025-02-13: T-1 eod_* + T0 preopen_*)
    zs_cols_eod = ["trade_date", "code6", "eod_indep_cnt", "eod_focused_indep_cnt", "eod_all_z60", "eod_all_surge60", "eod_repeat_ratio", "risk_alert_5d_cnt"]
    zs_eod = pq.read_table(SIM / "data/feature_store/zsxq_stock_pit_features.parquet", columns=zs_cols_eod).to_pandas()
    zs_eod["trade_date"] = zs_eod["trade_date"].astype(str).str[:10]
    zs_eod["code6"] = zs_eod["code6"].astype(str).str.zfill(6)
    zs_eod = zs_eod.rename(columns={
        "trade_date": "t1_date",
        "eod_indep_cnt": "t1_zsxq_indep_cnt",
        "eod_focused_indep_cnt": "t1_zsxq_focused_cnt",
        "eod_all_z60": "t1_zsxq_z60",
        "eod_all_surge60": "t1_zsxq_surge60",
        "eod_repeat_ratio": "t1_zsxq_repeat_ratio",
        "risk_alert_5d_cnt": "t1_zsxq_risk_5d",
    })
    univ = univ.merge(zs_eod, on=["t1_date", "code6"], how="left")

    zs_pre = pq.read_table(SIM / "data/feature_store/zsxq_stock_pit_features.parquet", columns=["trade_date", "code6", "preopen_indep_cnt", "preopen_z60"]).to_pandas()
    zs_pre["trade_date"] = zs_pre["trade_date"].astype(str).str[:10]
    zs_pre["code6"] = zs_pre["code6"].astype(str).str.zfill(6)
    zs_pre = zs_pre.rename(columns={"trade_date": "date", "preopen_indep_cnt": "t0_zsxq_preopen_cnt", "preopen_z60": "t0_zsxq_preopen_z60"})
    univ = univ.merge(zs_pre, on=["date", "code6"], how="left")

    # 2. TGB structured views (strictly pub_dt <= date 09:25:00 & tradable_at_open == True)
    sv = pq.read_table(SIM / "data/tgb_kol_structured_views.parquet").to_pandas()
    sv["date"] = sv["target_buy_date"].astype(str).str[:10]
    sv["code6"] = sv["code6"].astype(str).str.zfill(6)
    sv = sv[sv["tradable_at_open"].fillna(False) & (sv["pub_dt"].astype(str) <= (sv["date"] + " 09:25:00"))].copy()
    sv["is_core4"] = sv["tier"].astype(str) == "core4_strict"
    sv["is_conv_core"] = sv["conviction"].astype(str) == "core"
    sv["is_bull"] = sv["stance"].isin(["bullish_buy", "conditional_watch"])
    sv["is_pure_bull"] = sv["stance"].astype(str) == "bullish_buy"
    sv["is_bear"] = sv["stance"].isin(["bearish_avoid", "sold_exit"])
    tgb_agg = sv.groupby(["date", "code6"], as_index=False).agg(
        tgb_mention_cnt=("pid", "nunique"),
        tgb_kol_cnt=("kol", "nunique"),
        tgb_core4_cnt=("is_core4", "sum"),
        tgb_conv_core_cnt=("is_conv_core", "sum"),
        tgb_bull_cnt=("is_bull", "sum"),
        tgb_pure_bull_cnt=("is_pure_bull", "sum"),
        tgb_bear_cnt=("is_bear", "sum"),
    )
    univ = univ.merge(tgb_agg, on=["date", "code6"], how="left")

    # 3. Stock Wave Elo (strictly as_of_date <= t1_date via merge_asof)
    we = pq.read_table(
        SIM / "backtests_astock2/rd064_wave_leader_engine_20261214/stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "code6", "lead_cnt", "miss_streak", "fatigue_stage", "wave_elo_score", "last_wave_pct"],
    ).to_pandas()
    we["as_of_dt"] = pd.to_datetime(we["as_of_date"].astype(str).str[:10])
    we["code6"] = we["code6"].astype(str).str.zfill(6)
    we = we.sort_values(["as_of_dt", "code6"]).drop_duplicates(["code6", "as_of_dt"], keep="last")
    univ["t1_dt_tmp"] = pd.to_datetime(univ["t1_date"])
    univ = univ.sort_values(["t1_dt_tmp", "code6"], kind="mergesort")
    univ = pd.merge_asof(
        univ, we.rename(columns={"lead_cnt": "we_lead_cnt", "miss_streak": "we_miss_streak", "fatigue_stage": "we_fatigue_stage", "wave_elo_score": "we_elo_score", "last_wave_pct": "we_last_wave_pct"}),
        left_on="t1_dt_tmp", right_on="as_of_dt", by="code6", direction="backward",
    )
    univ.drop(columns=["t1_dt_tmp", "as_of_dt", "as_of_date"], errors="ignore", inplace=True)

    # 4. Anti-Whitehorse Score (strictly date == t1_date)
    aw = pq.read_table(
        SIM / "backtests_astock2/rd064_wave_leader_engine_20261214/anti_whitehorse_score_pit_5y.parquet",
        columns=["date", "code6", "archetype_tag", "anti_whitehorse_youzi_score"],
    ).to_pandas()
    aw["t1_date"] = aw["date"].astype(str).str[:10]
    aw["code6"] = aw["code6"].astype(str).str.zfill(6)
    aw = aw.drop_duplicates(["t1_date", "code6"], keep="last").rename(columns={"archetype_tag": "aw_tag", "anti_whitehorse_youzi_score": "aw_score"})
    univ = univ.merge(aw[["t1_date", "code6", "aw_tag", "aw_score"]], on=["t1_date", "code6"], how="left")

    # 5. SW2 Mainline Reflexivity (strictly trade_date == t1_date)
    iv = cbc.load_sw2_pit_intervals()
    mr = pq.read_table(
        c26.MR_PQ,
        columns=["trade_date", "theme_layer", "theme_name", "amt_surge_20d", "F_zt_1d", "score_track4_reflex", "F_spiral_break_alert"],
        filters=[("theme_layer", "==", "SW2")],
    ).to_pandas()
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr_map = dict(zip(
        zip(mr["trade_date"], mr["theme_name"].astype(str)),
        zip(mr["amt_surge_20d"].astype(float), mr["F_zt_1d"].astype(float), mr["score_track4_reflex"].astype(float), mr["F_spiral_break_alert"].astype(float)),
    ))
    sw2_names = [""] * len(univ)
    sw_surge = np.full(len(univ), np.nan)
    sw_zt1d = np.full(len(univ), np.nan)
    sw_t4 = np.full(len(univ), np.nan)
    sw_brk = np.full(len(univ), np.nan)
    for i, (d, c) in enumerate(zip(univ["t1_date"], univ["code6"])):
        sw = cbc.lookup_sw2_pit(str(c), str(d), iv)
        if sw:
            sw2_names[i] = sw
            v = mr_map.get((str(d), sw))
            if v is not None:
                sw_surge[i], sw_zt1d[i], sw_t4[i], sw_brk[i] = v
    univ["t1_sw2"] = sw2_names
    univ["t1_sw2_amt_surge20"] = sw_surge
    univ["t1_sw2_zt1d"] = sw_zt1d
    univ["t1_sw2_t4_reflex"] = sw_t4
    univ["t1_sw2_spiral_brk"] = sw_brk

    # 6. Check 5m bar coverage across local 5m parquet stores
    pairs_5m = set()
    for fp in sorted((SIM / "data").glob("*5m*.parquet")):
        if "queue" in fp.name or "open15m" in fp.name:
            continue
        sch = pq.ParquetFile(fp).schema_arrow.names
        if "c6" not in sch or "date" not in sch:
            continue
        tbl = pq.read_table(fp, columns=["c6", "date"]).to_pandas()
        pairs_5m.update(zip(tbl["date"].astype(str).str[:10], tbl["c6"].astype(str).str.zfill(6)))
    univ["has_5m"] = [(str(d), str(c)) in pairs_5m for d, c in zip(univ["date"], univ["code6"])]
    univ = univ.sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    print(f"[02] Attached ZSXQ/TGB/WE/AW/SW2/5m in {time.time()-t0:.1f}s | has_5m={univ['has_5m'].mean()*100:.1f}%")
    return univ


if __name__ == "__main__":
    ctx = c26.load_market_context()
    univ = pd.read_parquet(CACHE_DIR / "univ_base_pit.parquet")
    univ = compute_exits_for_univ(univ, ctx)
    univ = attach_lhb_seats(univ, ctx)
    univ = attach_extra_pit(univ)
    univ.to_parquet(CACHE_DIR / "univ_full_pit.parquet", index=False)
    print("Saved univ_full_pit.parquet:", univ.shape)
