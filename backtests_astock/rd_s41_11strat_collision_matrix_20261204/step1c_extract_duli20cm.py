#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1c_extract_duli20cm.py — Extract Tier-0 Core 2 (独立20cm L5+L6b) trades & MTM (2026-01-01..2026-12-04)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
if str(SIM / "scripts") not in sys.path:
    sys.path.insert(0, str(SIM / "scripts"))

import dual_core_temp_radar as dctr  # noqa: E402


def _build_20cm_mtm(
    dates: np.ndarray,
    adj_c: np.ndarray,
    ei: int,
    x_idx: int,
    e_adj_open: float,
    ex_px: float,
    fee_rt: float,
) -> list[list[Any]]:
    pairs: list[list[Any]] = []
    prev_adj = e_adj_open
    for tk in range(ei, x_idx + 1):
        dt_s = str(dates[tk])[:10]
        if tk < x_idx:
            ac_t = float(adj_c[tk]) if (np.isfinite(adj_c[tk]) and adj_c[tk] > 0) else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((ex_px * (1.0 - fee_rt)) / prev_adj)])
    return pairs


def extract_duli20cm_2026(
    df: pd.DataFrame,
    asof_date: str,
    lhb_1d_map: dict[tuple[str, str], tuple[float, int]],
    df_t2: pd.DataFrame | None,
    t2_cal: list[str],
    res_status: str,
) -> pd.DataFrame:
    """Exact L5+L6b extraction aligned 100% with dual_core_temp_radar._eval_core2_20cm_l5."""
    mkt_amt_map = df.groupby("date", sort=False)["amt_yi"].sum().to_dict()
    all_dates = sorted(df["date"].unique().tolist())
    date_pos = {d: i for i, d in enumerate(all_dates)}
    is_20 = df["code6"].astype(str).str[:3].isin(["300", "301", "688", "689"])
    sub = df[is_20 & (~df["is_st"])].copy()
    c20_codes = sub.loc[(sub["date"] >= "2026-01-01") & (sub["is_zt"]) & (sub["listed_days"] >= 10), "code6"].unique()
    sub = sub[sub["code6"].isin(c20_codes)]

    hist_cands: list[dict[str, Any]] = []
    pair_set: set[tuple[str, str]] = set()
    by_code: dict[str, dict[str, Any]] = {}
    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates, names = g["date"].to_numpy(), g["name"].to_numpy()
        opens, highs, adj_c = g["open"].to_numpy(float), g["high"].to_numpy(float), g["adj_close"].to_numpy(float)
        qfs, open_rets, amts = g["qfq_factor"].to_numpy(float), g["open_ret"].to_numpy(float), g["amt_yi"].to_numpy(float)
        ret20s, ldays = g["ret_20d"].to_numpy(float), g["listed_days"].to_numpy(np.int32)
        is_zt, is_yizi, is_dt = g["is_zt"].to_numpy(bool), g["is_yizi"].to_numpy(bool), g["is_dt"].to_numpy(bool)
        inst_1d_t1 = g["lhb_inst_net_1d_yi"].to_numpy(float)
        risk10, halt10, zdjk = g["reg_risk_10d"].to_numpy(np.int32), g["halt_10d"].to_numpy(np.int32), g["zdjk_active"].to_numpy(bool)
        by_code[c6] = {"dates": dates, "opens": opens, "highs": highs, "adj_c": adj_c, "qfs": qfs, "is_zt": is_zt, "is_dt": is_dt}

        for i in range(n):
            sd = str(dates[i])
            if sd < "2026-01-01" or sd >= asof_date or ldays[i] < 10 or (not is_zt[i]):
                continue
            ei = i + 1
            if ei >= n or (date_pos[str(dates[ei])] - date_pos[sd]) != 1:
                continue
            if (not np.isfinite(opens[ei])) or opens[ei] <= 0 or (not np.isfinite(adj_c[ei])) or is_yizi[ei]:
                continue
            mkt_a = float(mkt_amt_map.get(sd, 10000.0) or 10000.0)
            ldet = lhb_1d_map.get((sd, c6))
            i1d = float(ldet[0]) if ldet is not None else (float(inst_1d_t1[i]) if np.isfinite(inst_1d_t1[i]) else None)
            n_neg = int(ldet[1]) if ldet is not None else None
            norm_1d = (i1d / (mkt_a / 10000.0)) if (i1d is not None and mkt_a > 0) else None
            base_ok = (not bool(zdjk[i])) and (int(halt10[i]) == 0) and (int(risk10[i]) == 0)
            p1_ok = (i1d is not None) and (i1d >= 0.50) and (norm_1d is not None) and (norm_1d >= 0.50)
            if not (base_ok and p1_ok and float(amts[i]) >= 5.0):
                continue
            pair_set.add((sd, c6))
            hist_cands.append({
                "code6": c6, "name": str(names[i]), "signal_date": sd, "buy_date": str(dates[ei]),
                "i": i, "ei": ei, "n": n, "amt_yi": round(float(amts[i]), 2),
                "entry_gap_pct": round(float(open_rets[ei] * 100.0), 2),
                "lhb_inst_net_1d_yi": round(float(i1d), 4), "inst_1d_mkt1t_norm": round(float(norm_1d), 4),
                "n_inst_neg": n_neg, "ret_20d": round(float(ret20s[i]), 4) if np.isfinite(ret20s[i]) else None,
            })

    t2_map = dctr._resolve_table2_features(sorted(pair_set), df_t2, t2_cal)
    l5_cands = []
    for hc in hist_cands:
        t2f = t2_map.get((hc["signal_date"], hc["code6"]), dctr._table2_unavailable_fields())
        if t2f.get("resonance_status") != "OK" or int(t2f["best_sub_brk"]) != 0:
            continue
        sc6, sc_det, rsc = dctr._calc_sc6_and_rank(hc["inst_1d_mkt1t_norm"], hc["n_inst_neg"], hc["ret_20d"], t2f)
        if sc6 < 3:
            continue
        hc.update(t2f)
        hc["sc_6pt"], hc["sc_6pt_detail"], hc["rank_score"] = sc6, sc_det, rsc
        l5_cands.append(hc)

    l5_cands.sort(key=lambda x: (x["buy_date"], x["code6"]))
    kept_l5, last_pos = [], {}
    for hc in l5_cands:
        bp = date_pos[hc["buy_date"]]
        if hc["code6"] in last_pos and (bp - last_pos[hc["code6"]]) < 4:
            continue
        last_pos[hc["code6"]] = bp
        kept_l5.append(hc)

    rows = []
    for hc in kept_l5:
        arrs = by_code[hc["code6"]]
        dates, opens, highs, adj_c, qfs, is_zt, is_dt = (
            arrs["dates"], arrs["opens"], arrs["highs"], arrs["adj_c"], arrs["qfs"], arrs["is_zt"], arrs["is_dt"]
        )
        ei, n = hc["ei"], hc["n"]
        e_adj_open = float(opens[ei] / dctr._safe_qfq(qfs[ei]))
        d1_intra = float(adj_c[ei] / e_adj_open - 1.0)
        hit = None
        if d1_intra <= -0.04:
            for k_def in range(ei + 1, n):
                if not (np.isfinite(adj_c[k_def - 1]) and np.isfinite(opens[k_def]) and opens[k_def] > 0):
                    continue
                dt_px = math.floor(adj_c[k_def - 1] * dctr._safe_qfq(qfs[k_def]) * 0.80 * 100.0 + 0.5) / 100.0
                is_yz_dt = bool(is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (not np.isfinite(highs[k_def]) or highs[k_def] <= dt_px + 0.011))
                if not is_yz_dt:
                    hit = (float(opens[k_def] / dctr._safe_qfq(qfs[k_def])), k_def, str(dates[k_def]), "dt_defer_open" if k_def > ei + 1 else "D1Weak_D2Open")
                    break
        elif n - 1 >= ei + 3:
            for k in range(ei + 3, min(n - 1, ei + 7) + 1):
                if bool(is_zt[k]) and k < ei + 7:
                    if k == n - 1:
                        break
                    continue
                if not bool(is_dt[k]):
                    hit = (float(adj_c[k]), k, str(dates[k]), "D4_Close" if k == ei + 3 else f"D{k - ei + 1}_ZTExtExit")
                    break
                for k_def in range(k + 1, n):
                    if not (np.isfinite(adj_c[k_def - 1]) and np.isfinite(opens[k_def]) and opens[k_def] > 0):
                        continue
                    dt_px = math.floor(adj_c[k_def - 1] * dctr._safe_qfq(qfs[k_def]) * 0.80 * 100.0 + 0.5) / 100.0
                    is_yz_dt = bool(is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (not np.isfinite(highs[k_def]) or highs[k_def] <= dt_px + 0.011))
                    if not is_yz_dt:
                        hit = (float(opens[k_def] / dctr._safe_qfq(qfs[k_def])), k_def, str(dates[k_def]), "dt_defer_open")
                        break
                break
        x_idx = hit[1] if hit else (n - 1)
        ex_px = hit[0] if hit else float(adj_c[-1])
        net_030 = (ex_px / e_adj_open) * (1.0 - 0.0030) - 1.0
        net_080 = (ex_px / e_adj_open) * (1.0 - 0.0080) - 1.0
        segs30 = _build_20cm_mtm(dates, adj_c, ei, x_idx, e_adj_open, ex_px, 0.0030)
        segs80 = _build_20cm_mtm(dates, adj_c, ei, x_idx, e_adj_open, ex_px, 0.0080)
        rec = {k: v for k, v in hc.items() if k not in ("i", "ei", "n")}
        rec.update({
            "exit_date": str(dates[x_idx])[:10], "exit_hhmm": 925 if (hit and ("Open" in hit[3] or "defer" in hit[3])) else 1500,
            "exit_reason": hit[3] if hit else "Pending_MTM", "is_settled": hit is not None,
            "net_ret": float(net_030), "net_ret_080": float(net_080),
            "mtm_pairs_json": json.dumps(segs30), "mtm_pairs_080_json": json.dumps(segs80),
        })
        rows.append(rec)

    tdf = pd.DataFrame(rows).sort_values(["buy_date", "rank_score", "amt_yi", "code6"], ascending=[True, False, False, True], kind="mergesort").reset_index(drop=True)
    # Exact L6b SymDualEQ causal switch per buy_date
    is_off, hist_cohorts, sw_by_day = False, [], {}
    settled_df = tdf[tdf["is_settled"]].copy()
    by_day = settled_df.groupby("buy_date", sort=True).agg(exit_date=("exit_date", "max"), net030=("net_ret", lambda s: round(float(s.mean() * 100.0), 2))).reset_index()
    for r in by_day.itertuples(index=False):
        bd = str(r.buy_date)
        settled = sorted([x for x in hist_cohorts if x[0] < bd], key=lambda x: x[0])
        if not is_off:
            if len(settled) >= 3 and sum(1 for x in settled[-3:] if x[1] > 0) <= 1 and float(np.mean([x[1] for x in settled[-3:]])) < 0:
                is_off = True
            if len(settled) >= 2 and settled[-1][1] < -3.0 and settled[-2][1] < -3.0:
                is_off = True
        else:
            if len(settled) >= 1 and settled[-1][1] > 3.0:
                is_off = False
            elif len(settled) >= 2 and float(np.mean([settled[-1][1], settled[-2][1]])) > 1.0:
                is_off = False
        sw_by_day[bd] = not is_off
        hist_cohorts.append((str(r.exit_date), float(r.net030)))
    tdf["l6b_switch_on"] = tdf["buy_date"].map(lambda d: sw_by_day.get(d, True))
    return tdf
