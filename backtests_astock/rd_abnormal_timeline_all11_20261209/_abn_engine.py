#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""PIT abnormal fluctuation & regulatory engine (2021-01-04 ~ 2026-12-08)."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

IDX5_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json"
PB_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/v3_deps/policy_bottom_daily_pit_2016_2026.parquet"
KPL_SEV_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/kpl/severe_his.json"


def load_benchmarks(sfc: pd.DataFrame, all_dts: list[str]) -> dict[str, dict[str, float]]:
    """Build daily close index dicts for SH10, SZ10, CYB (cw proxy), STAR50 (spliced), HS300."""
    with open(IDX5_PATH, encoding="utf-8") as f:
        idx5 = json.load(f)
    sh_idx = {d: float(v["close"] if isinstance(v, dict) else v) for d, v in idx5["sh000002"].items()}
    sz_idx = {d: float(v["close"] if isinstance(v, dict) else v) for d, v in idx5["sz399107"].items()}
    hs300 = {d: float(v["close"] if isinstance(v, dict) else v) for d, v in idx5["sh000300"].items()}

    d2pos = {d: i for i, d in enumerate(all_dts)}
    pb = pd.read_parquet(PB_PATH, columns=["date", "star50_close"])
    star50_idx = pb.set_index("date")["star50_close"].to_dict()

    c2 = sfc["code6"].str[:2]
    w = sfc["float_mv_yi"].fillna(0.0).clip(lower=0.0)
    cyb_sub = sfc[c2 == "30"].assign(_w=w[c2 == "30"])
    cyb_r = (
        cyb_sub.groupby("date")
        .apply(lambda g: float(np.average(g["ret"], weights=g["_w"])) if g["_w"].sum() > 0 else float(g["ret"].mean()), include_groups=False)
        .reindex(all_dts).fillna(0.0)
    )
    cyb_cw_idx = (1.0 + cyb_r).cumprod().to_dict()

    kcb_sub = sfc[c2 == "68"].assign(_w=w[c2 == "68"])
    top50_kcb = set(kcb_sub[kcb_sub["date"] == "2026-11-27"].nlargest(50, "float_mv_yi")["code6"])
    kcb_t50_r = (
        kcb_sub[kcb_sub["code6"].isin(top50_kcb)]
        .groupby("date")
        .apply(lambda g: float(np.average(g["ret"], weights=g["_w"])) if g["_w"].sum() > 0 else float(g["ret"].mean()), include_groups=False)
        .reindex(all_dts).fillna(0.0)
    )
    for d in all_dts:
        if d > "2026-11-27" and d not in star50_idx:
            prev = all_dts[d2pos[d] - 1]
            star50_idx[d] = star50_idx[prev] * (1.0 + kcb_t50_r[d])

    return {"60": sh_idx, "00": sz_idx, "30": cyb_cw_idx, "68": star50_idx, "hs300": hs300}


def compute_stock_pit_abnormal(
    dts: list[str], ac: list[float], ld: list[float], mi: list[int],
    imap_arr: list[float], th_ord: float, need_mask: list[bool]
) -> dict[str, list]:
    """Fast pure-Python strictly causal daily abnormal flags & trigger headroom at day t close."""
    n = len(dts)
    chain = [1.0] * n
    for t in range(1, n):
        v_cur = imap_arr[mi[t]]
        v_pm = imap_arr[mi[t] - 1]
        if v_cur > 0.0 and v_pm > 0.0:
            chain[t] = chain[t - 1] * (v_cur / v_pm)
        else:
            chain[t] = chain[t - 1]

    ord_trig = [False] * n
    ord_cnt_10d = [0] * n
    dev10 = [0.0] * n
    dev30 = [0.0] * n
    trig10 = [False] * n
    trig30 = [False] * n
    space10_t1 = [100.0] * n
    space30_t1 = [200.0] * n
    sev_any = [False] * n

    f_ord = f10 = f30 = 0
    for t in range(1, n):
        at = ac[t]
        if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
            f_ord = f10 = f30 = t
            continue
        if mi[t] - mi[t - 1] > 1:
            if t - 1 > f_ord: f_ord = t - 1
            if t - 1 > f10: f10 = t - 1
            if t - 1 > f30: f30 = t - 1

        ct = chain[t]
        nd = need_mask[t]

        # A. Ordinary abnormal (3d >= 20% / 30%)
        lo3 = f_ord if f_ord > t - 3 else t - 3
        if lo3 <= t - 1:
            d3_pos, d3_neg = -999.0, 999.0
            for b in range(lo3, t):
                v = (at / ac[b] - ct / chain[b]) * 100.0
                if v > d3_pos: d3_pos = v
                if v < d3_neg: d3_neg = v
            if d3_pos >= th_ord:
                ord_trig[t] = True
            if d3_pos >= th_ord or d3_neg <= -th_ord:
                f_ord = t
        lo_c = 0 if t - 9 < 0 else t - 9
        ord_c = sum(1 for u in range(lo_c, t + 1) if ord_trig[u])
        ord_cnt_10d[t] = ord_c

        # B. 10d100%
        lo10 = f10 if f10 > t - 10 else t - 10
        if lo10 <= t - 1:
            mn_ac10 = min(ac[lo10:t])
            if nd or at >= 1.45 * mn_ac10:
                v10 = -999.0
                for b in range(lo10, t):
                    v = (at / ac[b] - ct / chain[b]) * 100.0
                    if v > v10: v10 = v
                dev10[t] = v10
                if v10 >= 100.0:
                    trig10[t] = True
                    space10_t1[t] = 100.0 - v10
                elif nd:
                    ln10 = f10 if f10 > t - 9 else t - 9
                    mn_sp = 9999.0
                    for b in range(ln10, t + 1):
                        sp = (ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0
                        if sp < mn_sp: mn_sp = sp
                    space10_t1[t] = mn_sp
        if trig10[t]:
            f10 = t

        # C. 30d200%
        lo30 = f30 if f30 > t - 30 else t - 30
        if lo30 <= t - 1:
            mn_ac30 = min(ac[lo30:t])
            if nd or at >= 2.25 * mn_ac30:
                v30 = -999.0
                for b in range(lo30, t):
                    v = (at / ac[b] - ct / chain[b]) * 100.0
                    if v > v30: v30 = v
                dev30[t] = v30
                if v30 >= 200.0:
                    trig30[t] = True
                    space30_t1[t] = 200.0 - v30
                elif nd:
                    ln30 = f30 if f30 > t - 29 else t - 29
                    mn_sp30 = 9999.0
                    for b in range(ln30, t + 1):
                        sp = (ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0
                        if sp < mn_sp30: mn_sp30 = sp
                    space30_t1[t] = mn_sp30
        if trig30[t]:
            f30 = t

        sev_any[t] = trig10[t] or trig30[t] or (ord_c >= 4)

    sev_10d = [False] * n
    sev_30d = [False] * n
    sev_prior_10d = [False] * n
    sev_prior_30d = [False] * n
    for t in range(n):
        if not need_mask[t]:
            continue
        if any(sev_any[max(0, t - 9):t + 1]): sev_10d[t] = True
        if any(sev_any[max(0, t - 29):t + 1]): sev_30d[t] = True
        if t > 0 and any(sev_any[max(0, t - 9):t]): sev_prior_10d[t] = True
        if t > 0 and any(sev_any[max(0, t - 29):t]): sev_prior_30d[t] = True

    return {
        "ord_trig": ord_trig, "ord_cnt_10d": ord_cnt_10d,
        "dev10": dev10, "trig10": trig10, "space10_t1": space10_t1,
        "dev30": dev30, "trig30": trig30, "space30_t1": space30_t1,
        "sev_any": sev_any, "sev_10d": sev_10d, "sev_30d": sev_30d,
        "sev_prior_10d": sev_prior_10d, "sev_prior_30d": sev_prior_30d,
    }
