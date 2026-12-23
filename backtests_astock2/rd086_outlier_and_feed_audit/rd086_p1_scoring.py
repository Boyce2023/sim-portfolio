#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD086 Part 1B: Structure scorers (orig vs no_yizi vs no_top1 vs winsor5/7) and row builder."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from rd086_p1_loader import COST_RT, limit_up_thresh


def score_v2_from_arrays(
    gaps: np.ndarray, mcaps: np.ndarray, t0_std: float, lu_cnt: int, lu_med: float | None, r20: float
) -> dict[str, Any]:
    if len(gaps) < 2:
        return {"v2": 0.0, "tier": "B", "std": 0.0, "bowley": 0.0, "top1_sh": 0.0, "mc_diff": 0.0, "strong": False}
    order = np.argsort(-gaps)
    arr = gaps[order]
    mc = np.maximum(mcaps[order], 0.0)
    mu, sd = float(arr.mean()), float(arr.std(ddof=0))
    q75, q50, q25 = np.percentile(arr, [75, 50, 25])
    iqr = float(q75 - q25)
    bowley = float((q75 + q25 - 2.0 * q50) / iqr) if iqr > 1e-6 else 0.0
    pos = np.maximum(arr, 0.0)
    pos_sum = float(pos.sum())
    top1_sh = float(pos[0] / pos_sum) if pos_sum > 0.2 else 0.0
    strong = bool((sd >= 2.0) or (top1_sh >= 0.45))
    mc_diff = float(np.sum(arr * mc) / mc.sum() - mu) if mc.sum() > 0 else 0.0
    climax_dead = (lu_cnt >= 4) and ((lu_med if lu_med is not None else 0.0) < 2.0)
    climax_soft = (lu_cnt >= 4) and ((lu_med if lu_med is not None else 0.0) >= 2.0)
    p1 = 2.0 if strong else -1.0
    p2 = 2.0 if bowley >= 0.25 else (0.5 if bowley > -0.15 else -1.5)
    p3 = 1.5 if mc_diff <= -0.30 else (-1.0 if abs(mc_diff) < 0.15 else 0.0)
    p4 = 1.0 if t0_std >= 3.5 else 0.0
    p5 = -2.5 if climax_dead else (-0.5 if climax_soft else (0.5 if lu_cnt in (1, 2) else 0.0))
    p6 = 1.0 if r20 <= 5.0 else (-1.0 if r20 >= 18.0 else 0.0)
    v2 = round(p1 + p2 + p3 + p4 + p5 + p6, 1)
    tier = "S" if v2 >= 2.5 else ("A" if v2 >= 0.5 else "B")
    return {"v2": v2, "tier": tier, "std": sd, "bowley": bowley, "top1_sh": top1_sh, "mc_diff": mc_diff, "strong": strong}


def compute_c1_features(sig: pd.DataFrame, pools: dict[str, list[str]], by_code: dict, all_dts: list[str], dt_idx: dict, csi: dict) -> pd.DataFrame:
    recs = []
    for r in sig.itertuples(index=False):
        tdt, bdt = str(r.trade_date)[:10], str(r.buy_date)[:10]
        ti, bi = dt_idx.get(tdt), dt_idx.get(bdt)
        codes = pools.get(r.l3_name_1, [])
        if ti is None or bi is None or not codes:
            continue
        dt5 = all_dts[min(bi + 4, len(all_dts) - 1)]
        dt10 = all_dts[min(bi + 9, len(all_dts) - 1)]
        dt15 = all_dts[min(bi + 14, len(all_dts) - 1)]
        rows_stk, d1s, d5s, d10s, d15s, t0_rets, r20s = [], [], [], [], [], [], []
        for c in codes:
            cm = by_code.get(c, {})
            pb, bb = cm.get(tdt), cm.get(bdt)
            if not pb or not bb or pb[3] <= 0 or bb[0] <= 0 or bb[4] <= 0:
                continue
            gap = (bb[0] / pb[3] - 1.0) * 100.0
            th = limit_up_thresh(c)
            is_yizi_open = (gap >= th) or (bb[0] == bb[1] == bb[2] and gap >= th - 0.5)
            t0_r, is_t0_lu = np.nan, False
            if ti > 0:
                ppb = cm.get(all_dts[ti - 1])
                if ppb and ppb[3] > 0:
                    t0_r = (pb[3] / ppb[3] - 1.0) * 100.0
                    t0_rets.append(t0_r)
                    is_t0_lu = t0_r >= th
            if ti >= 20:
                p20 = cm.get(all_dts[ti - 20])
                if p20 and p20[3] > 0:
                    r20s.append((pb[3] / p20[3] - 1.0) * 100.0)
            rows_stk.append((c, gap, is_yizi_open, is_t0_lu, pb[5], pb[6]))
            if not is_yizi_open:
                d1s.append((bb[3] / bb[0] - 1.0) * 100.0)
                for arr_d, d_h in ((d5s, dt5), (d10s, dt10), (d15s, dt15)):
                    bh = cm.get(d_h)
                    if bh and bh[3] > 0:
                        arr_d.append((bh[3] / bb[0] - 1.0) * 100.0)
        if len(rows_stk) < 4 or not d5s:
            continue
        rows_stk.sort(key=lambda x: x[1], reverse=True)
        gaps = np.array([x[1] for x in rows_stk], dtype=float)
        yizi = np.array([x[2] for x in rows_stk], dtype=bool)
        amts = np.array([max(x[4], 0.0) for x in rows_stk], dtype=float)
        mcaps = np.array([max(x[5], 0.0) for x in rows_stk], dtype=float)
        lu_gaps = [x[1] for x in rows_stk if x[3]]
        lu_cnt = len(lu_gaps)
        lu_med = float(np.median(lu_gaps)) if lu_gaps else None
        t0_std = float(np.std(t0_rets, ddof=0)) if t0_rets else 0.0
        r20 = float(np.mean(r20s)) if r20s else 0.0

        s_orig = score_v2_from_arrays(gaps, mcaps, t0_std, lu_cnt, lu_med, r20)
        buy_mask = ~yizi
        s_noyz = score_v2_from_arrays(gaps[buy_mask], mcaps[buy_mask], t0_std, lu_cnt, lu_med, r20) if buy_mask.sum() >= 3 else s_orig
        s_not1 = score_v2_from_arrays(gaps[1:], mcaps[1:], t0_std, lu_cnt, lu_med, r20)
        s_win5 = score_v2_from_arrays(np.clip(gaps, -10.0, 5.0), mcaps, t0_std, lu_cnt, lu_med, r20)
        s_win7 = score_v2_from_arrays(np.clip(gaps, -10.0, 7.0), mcaps, t0_std, lu_cnt, lu_med, r20)

        mkt = float(r.mkt_t1_gap)
        cb, c5, c10, c15 = csi.get(bdt, (0, 0)), csi.get(dt5, (0, 0)), csi.get(dt10, (0, 0)), csi.get(dt15, (0, 0))
        cd1 = (cb[1] / cb[0] - 1) * 100 if cb[0] > 0 else 0.0
        cd5 = (c5[1] / cb[0] - 1) * 100 if cb[0] > 0 and c5[1] > 0 else 0.0
        cd10 = (c10[1] / cb[0] - 1) * 100 if cb[0] > 0 and c10[1] > 0 else 0.0
        cd15 = (c15[1] / cb[0] - 1) * 100 if cb[0] > 0 and c15[1] > 0 else 0.0
        d1_m, d5_m, d10_m, d15_m = float(np.mean(d1s)), float(np.mean(d5s)), float(np.mean(d10s)), float(np.mean(d15s))
        recs.append({
            "trade_date": tdt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
            "l3_name": r.l3_name_1, "c1_buy": bool(r.c1_buy), "pre_alert": bool(r.pre_alert),
            "n_stk": len(gaps), "n_yizi": int(yizi.sum()), "has_yizi": int(yizi.sum() > 0),
            "mkt_gap": mkt, "raw_mean_ex": float(gaps.mean()) - mkt,
            "buy_mean_ex": float(gaps[buy_mask].mean()) - mkt if buy_mask.any() else np.nan,
            "ex_top1_ex": float(gaps[1:].mean()) - mkt,
            "trim_sym1_ex": float(gaps[1:-1].mean()) - mkt if len(gaps) >= 5 else float(np.median(gaps)) - mkt,
            "win5_ex": float(np.clip(gaps, -10, 5).mean()) - mkt,
            "win7_ex": float(np.clip(gaps, -10, 7).mean()) - mkt,
            "med_ex": float(np.median(gaps)) - mkt,
            "mcap_ex": (float(np.sum(gaps * mcaps) / mcaps.sum()) if mcaps.sum() > 0 else float(gaps.mean())) - mkt,
            "amt_ex": (float(np.sum(gaps * amts) / amts.sum()) if amts.sum() > 0 else float(gaps.mean())) - mkt,
            "br_mkt": float((gaps > mkt).mean()), "br_ge1": float((gaps >= 1.0).mean()), "br_ge2": float((gaps >= 2.0).mean()),
            "top1_gap": float(gaps[0]), "top2_gap": float(gaps[1]), "top1_lead": float(gaps[0] - gaps[1]),
            "top1_drag": float(gaps.mean() - gaps[1:].mean()), "lu_cnt": lu_cnt, "lu_med": lu_med if lu_med is not None else np.nan,
            "std_orig": s_orig["std"], "std_noyz": s_noyz["std"], "bowley_orig": s_orig["bowley"], "bowley_noyz": s_noyz["bowley"],
            "v2_orig": s_orig["v2"], "tier_orig": s_orig["tier"],
            "v2_noyz": s_noyz["v2"], "tier_noyz": s_noyz["tier"],
            "v2_not1": s_not1["v2"], "tier_not1": s_not1["tier"],
            "v2_win5": s_win5["v2"], "tier_win5": s_win5["tier"],
            "v2_win7": s_win7["v2"], "tier_win7": s_win7["tier"],
            "d1_net_ex300": d1_m - cd1 - COST_RT, "d5_net_ex300": d5_m - cd5 - COST_RT,
            "d10_net_ex300": d10_m - cd10 - COST_RT, "d15_net_ex300": d15_m - cd15 - COST_RT,
            "d1_raw": d1_m, "d5_raw": d5_m, "d10_raw": d10_m,
        })
    return pd.DataFrame(recs)
