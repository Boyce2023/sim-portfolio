#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""5-minute 14:55 execution calibration & 2026-12-01 -> 2026-12-02 ZSXQ/KPL real-world audit."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _tc_data_loader import BAR5M_PARQ, QMT1M_PARQ, ZSXQ_DAILY_JSONL, ZSXQ_LEDGER_JSONL


def calibrate_1455_and_rush_tp(
    t_arr: np.ndarray,
    j_arr: np.ndarray,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Measure exact (15:00 close / 14:55 close - 1) bps on divergence pullback stocks & 5m T+1 rush TP."""
    dates = data["dates"]
    codes = data["codes"]
    ac = data["adj_close"]
    qfq = data["qfq"]

    bar5 = pd.read_parquet(BAR5M_PARQ, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    b55 = bar5[bar5["hhmm_int"] == 1455].set_index(["c6", "date"])["close"].to_dict()
    b00 = bar5[bar5["hhmm_int"] == 1500].set_index(["c6", "date"])["close"].to_dict()

    # Build T+1 5m bars map for dates <= 2026-11-13
    bar5_t1 = bar5[bar5["hhmm_int"] >= 935]
    t1_groups: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for (c6, dt_s), grp in bar5_t1.groupby(["c6", "date"], sort=False):
        t1_groups[(str(c6), str(dt_s))] = (
            grp["high"].to_numpy(dtype=np.float64),
            grp["close"].to_numpy(dtype=np.float64),
        )
    del bar5, bar5_t1

    diffs_bps = []
    ret_1455_to_t1c = []
    ret_1500_to_t1c = []
    ret_tp3 = []
    ret_tp5 = []
    ret_1455_open = []

    T = data["T"]
    for idx in range(len(t_arr)):
        ti = int(t_arr[idx])
        j = int(j_arr[idx])
        if ti + 1 >= T:
            continue
        ds = str(dates[ti])
        ds1 = str(dates[ti + 1])
        c6 = str(codes[j])
        p55 = b55.get((c6, ds))
        p00 = b00.get((c6, ds))
        if p55 is None or p00 is None or p55 <= 0 or p00 <= 0:
            continue
        diffs_bps.append((p00 / p55 - 1.0) * 10000.0)

        # Next day return (adj scale converted to T day nominal scale via qfq[ti+1]/qfq[ti] if same qfq)
        c_t1_adj = float(ac[ti + 1, j])
        c_t0_adj = float(ac[ti, j])
        o_t1_adj = float(data["adj_open"][ti + 1, j])
        if not (np.isfinite(c_t1_adj) and np.isfinite(c_t0_adj) and c_t0_adj > 0):
            continue
        p55_adj = p55 / float(qfq[ti, j])
        r_55_c = c_t1_adj / p55_adj - 1.0
        r_00_c = c_t1_adj / c_t0_adj - 1.0
        r_55_o = o_t1_adj / p55_adj - 1.0
        ret_1455_to_t1c.append(r_55_c)
        ret_1500_to_t1c.append(r_00_c)
        ret_1455_open.append(r_55_o)

        # 5m intraday TP3 / TP5 check on T+1 (if no ex-div jump)
        bars = t1_groups.get((c6, ds1))
        if bars is not None and abs(float(qfq[ti + 1, j]) / float(qfq[ti, j]) - 1.0) < 1e-4:
            hi_arr, cl_arr = bars
            # If open already >= +3%, sell at open; else first bar high >= p55*(1+tp)
            def sim_tp(tp: float) -> float:
                tgt = p55 * (1.0 + tp)
                if o_t1_adj / p55_adj - 1.0 >= tp:
                    return o_t1_adj / p55_adj - 1.0
                hits = np.where(hi_arr >= tgt)[0]
                if len(hits) > 0:
                    return tp
                return r_55_c
            ret_tp3.append(sim_tp(0.03))
            ret_tp5.append(sim_tp(0.05))

    d_arr = np.array(diffs_bps, dtype=np.float64)
    return {
        "matched_5m_n": int(len(d_arr)),
        "close_vs_1455_mean_bps": round(float(np.mean(d_arr)), 2) if len(d_arr) else None,
        "close_vs_1455_median_bps": round(float(np.median(d_arr)), 2) if len(d_arr) else None,
        "close_vs_1455_std_bps": round(float(np.std(d_arr)), 2) if len(d_arr) else None,
        "r_1455_to_t1c_mean_pct": round(float(np.mean(ret_1455_to_t1c)) * 100, 3) if ret_1455_to_t1c else None,
        "r_1500_to_t1c_mean_pct": round(float(np.mean(ret_1500_to_t1c)) * 100, 3) if ret_1500_to_t1c else None,
        "r_1455_to_t1o_mean_pct": round(float(np.mean(ret_1455_open)) * 100, 3) if ret_1455_open else None,
        "tp_sample_n": int(len(ret_tp3)),
        "tp3_mean_pct": round(float(np.mean(ret_tp3)) * 100, 3) if ret_tp3 else None,
        "tp5_mean_pct": round(float(np.mean(ret_tp5)) * 100, 3) if ret_tp5 else None,
    }


def analyze_20261201_to_1202_slice(data: dict[str, Any]) -> dict[str, Any]:
    """Detailed live-slice audit of 2026-12-01 divergence pullback -> 2026-12-02 returns & ZSXQ/community mentions."""
    d2i = data["d2i"]
    if "2026-12-01" not in d2i or "2026-12-02" not in d2i:
        return {"error": "Missing 2026-12-01 or 2026-12-02 in market data"}
    t1 = d2i["2026-12-01"]
    t2 = d2i["2026-12-02"]
    t_b1 = d2i["2026-11-30"]
    t_b2 = d2i["2026-11-27"]

    codes = data["codes"]
    c6_to_name = data["c6_to_name"]
    name_re = data["name_re"]
    code_re = data["code_re"]
    name_to_c6 = data["name_to_c6"]
    c2j = data["c2j"]

    # Map KPL theme ranks from 2026-11-27 and 2026-11-30
    kpl_1127 = {p["plate"]: (p["rank"], set(p["j_list"])) for p in data["kpl_clean"].get("2026-11-27", [])}
    kpl_1130 = {p["plate"]: (p["rank"], set(p["j_list"])) for p in data["kpl_clean"].get("2026-11-30", [])}
    best_theme: dict[int, tuple[int, str, bool]] = {}
    for src_kpl in (kpl_1130, kpl_1127):
        for pname, (rk, jset) in src_kpl.items():
            for j in jset:
                if j not in best_theme or rk < best_theme[j][0]:
                    best_theme[j] = (rk, pname, True)

    # Parse QMT 1m archive on 12-01 and 12-02 if available
    q1 = pd.read_parquet(QMT1M_PARQ, columns=["c6", "dt", "hhmm", "close"])
    q_1201_1455 = q1[(q1["dt"] == "2026-12-01") & (q1["hhmm"] == 1455)].set_index("c6")["close"].to_dict()
    q_1202_1455 = q1[(q1["dt"] == "2026-12-02") & (q1["hhmm"] == 1455)].set_index("c6")["close"].to_dict()

    # Parse ZSXQ daily posts (2026-12-01 15:00 .. 2026-12-02 09:15)
    zsxq_after_mentions: Counter[int] = Counter()
    zsxq_preopen_mentions: Counter[int] = Counter()
    zsxq_sample_titles: dict[int, list[str]] = defaultdict(list)
    if ZSXQ_DAILY_JSONL.exists():
        for ln in ZSXQ_DAILY_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            pt = str(obj.get("parsed_time") or "")
            txt = str(obj.get("text") or "")
            js = set()
            for m in code_re.findall(txt):
                if m in c2j:
                    js.add(c2j[m])
            for nm in name_re.findall(txt):
                c6 = name_to_c6.get(nm)
                if c6 and c6 in c2j:
                    js.add(c2j[c6])
            head = txt.splitlines()[0][:45] if txt.splitlines() else ""
            for j in js:
                if pt.startswith("2026-12-01"):
                    zsxq_after_mentions[j] += 1
                else:
                    zsxq_preopen_mentions[j] += 1
                if len(zsxq_sample_titles[j]) < 2 and head:
                    zsxq_sample_titles[j].append(f"{pt[5:]}|{head}")

    zsxq_1201_0835: set[int] = set()
    if ZSXQ_LEDGER_JSONL.exists():
        for ln in ZSXQ_LEDGER_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if obj.get("as_of_date") == "2026-12-01":
                c6 = str(obj.get("code", "")).zfill(6)
                if c6 in c2j:
                    zsxq_1201_0835.add(c2j[c6])

    csi_ret_1202 = float(data["csi300_c"][t2] / data["csi300_c"][t1] - 1.0)
    rows = []
    for j in range(data["N"]):
        if not (data["has_trade"][t1, j] and data["has_trade"][t2, j]):
            continue
        if data["is_st"][t1, j] or data["days_listed"][t1, j] < 20:
            continue
        if data["close_raw"][t1, j] < 2.0 or data["amt"][t1, j] < 5e7:
            continue
        r1 = float(data["ret1"][t1, j])
        r2 = float(data["ret1"][t2, j])
        og2 = float(data["open_gap"][t2, j])
        hi2 = float(data["adj_high"][t2, j] / data["adj_close"][t1, j] - 1.0)
        if not (np.isfinite(r1) and np.isfinite(r2)):
            continue
        c6 = str(codes[j])
        rk, pname, _ = best_theme.get(j, (99, "非爆发主线", False))
        comm_pit = int(
            data["xq_2d_pit"][t1, j]
            + data["jyg_pre14"][t1, j] + data["jyg_full"][t_b1, j]
            + data["tgb_pre14"][t1, j] + data["tgb_full"][t_b1, j]
        )
        xq_t1_pit = int(data["xq_2d_pit"][t1, j])
        jyg_t1_pit = int(data["jyg_pre14"][t1, j] + data["jyg_full"][t_b1, j])
        tgb_t1_pit = int(data["tgb_pre14"][t1, j] + data["tgb_full"][t_b1, j])
        z_tot = int(zsxq_after_mentions[j] + zsxq_preopen_mentions[j])
        rows.append({
            "code": c6, "name": c6_to_name.get(c6, c6), "board": int(data["board"][j]),
            "ret_1201": r1, "amt_1201_yi": round(float(data["amt"][t1, j]) / 1e8, 2),
            "burst_zt": bool(data["is_zt"][t_b1, j] or data["is_zt"][t_b2, j]),
            "kpl_rk": rk, "kpl_plate": pname,
            "comm_pit_cnt": comm_pit, "xq_t1_pit": xq_t1_pit, "jyg_t1_pit": jyg_t1_pit, "tgb_t1_pit": tgb_t1_pit,
            "zsxq_0835_1201": j in zsxq_1201_0835,
            "zsxq_after_cnt": int(zsxq_after_mentions[j]),
            "zsxq_pre_1202_cnt": int(zsxq_preopen_mentions[j]),
            "zsxq_tot_cnt": z_tot,
            "zsxq_note": zsxq_sample_titles[j][0] if zsxq_sample_titles[j] else "",
            "open_gap_1202": og2, "high_ret_1202": hi2, "ret_1202": r2,
            "excess_csi300_1202": r2 - csi_ret_1202,
            "qmt_1455_1201": q_1201_1455.get(c6), "qmt_1455_1202": q_1202_1455.get(c6),
        })

    df = pd.DataFrame(rows)
    pb = df[(df["ret_1201"] >= -0.09) & (df["ret_1201"] <= -0.01) & (~df["code"].isin([]))].copy()
    up_chase = df[df["ret_1201"] >= 0.03].copy()

    def summ(sub_df: pd.DataFrame) -> dict[str, Any]:
        if len(sub_df) == 0:
            return {"n": 0}
        return {
            "n": int(len(sub_df)),
            "mean_ret_1202_pct": round(float(sub_df["ret_1202"].mean()) * 100, 3),
            "med_ret_1202_pct": round(float(sub_df["ret_1202"].median()) * 100, 3),
            "mean_open_1202_pct": round(float(sub_df["open_gap_1202"].mean()) * 100, 3),
            "mean_high_1202_pct": round(float(sub_df["high_ret_1202"].mean()) * 100, 3),
            "win_rate_pct": round(float((sub_df["ret_1202"] > 0).mean()) * 100, 1),
            "excess_csi_pct": round(float(sub_df["excess_csi300_1202"].mean()) * 100, 3),
        }

    pb_top1 = pb[pb["kpl_rk"] == 1]
    pb_top3 = pb[pb["kpl_rk"] <= 3]
    pb_top6 = pb[pb["kpl_rk"] <= 6]
    pb_non = pb[pb["kpl_rk"] == 99]

    pb_comm_yes = pb[pb["comm_pit_cnt"] > 0]
    pb_comm_no = pb[pb["comm_pit_cnt"] == 0]
    pb_t3_comm_yes = pb_top3[pb_top3["comm_pit_cnt"] > 0]
    pb_t3_comm_no = pb_top3[pb_top3["comm_pit_cnt"] == 0]

    pb_zsxq_yes = pb[pb["zsxq_tot_cnt"] > 0]
    pb_zsxq_no = pb[pb["zsxq_tot_cnt"] == 0]
    pb_t3_zsxq_yes = pb_top3[pb_top3["zsxq_tot_cnt"] > 0]
    pb_t3_zsxq_no = pb_top3[pb_top3["zsxq_tot_cnt"] == 0]
    pb_non_zsxq_yes = pb_non[pb_non["zsxq_tot_cnt"] > 0]
    pb_non_zsxq_no = pb_non[pb_non["zsxq_tot_cnt"] == 0]
    pb_non_comm_yes = pb_non[pb_non["comm_pit_cnt"] > 0]
    pb_non_comm_no = pb_non[pb_non["comm_pit_cnt"] == 0]
    pb_zsxq_0835 = pb[pb["zsxq_0835_1201"]]
    up_zsxq_yes = up_chase[up_chase["zsxq_tot_cnt"] > 0]
    up_zsxq_hi6 = df[(df["ret_1201"] >= 0.06) & (df["zsxq_tot_cnt"] > 0)]

    # Top concrete examples
    ex_pb_zsxq = pb_zsxq_yes.sort_values(["kpl_rk", "amt_1201_yi"], ascending=[True, False]).head(12).to_dict("records")
    ex_pb_comm = pb_t3_comm_yes.sort_values(["comm_pit_cnt", "amt_1201_yi"], ascending=[False, False]).head(12).to_dict("records")
    ex_pb_top3_amt = pb_top3.sort_values("amt_1201_yi", ascending=False).head(12).to_dict("records")

    return {
        "csi300_1202_pct": round(csi_ret_1202 * 100, 3),
        "all_a_pullback_9to1": summ(pb),
        "kpl_top1_pullback": summ(pb_top1),
        "kpl_top3_pullback": summ(pb_top3),
        "kpl_top6_pullback": summ(pb_top6),
        "non_mainline_pullback": summ(pb_non),
        "pit_comm_mentioned_pullback": summ(pb_comm_yes),
        "pit_comm_unmentioned_pullback": summ(pb_comm_no),
        "top3_and_pit_comm_yes": summ(pb_t3_comm_yes),
        "top3_and_pit_comm_no": summ(pb_t3_comm_no),
        "zsxq_0835_1201_pit_pullback": summ(pb_zsxq_0835),
        "top3_and_zsxq_ov_yes": summ(pb_t3_zsxq_yes),
        "top3_and_zsxq_ov_no": summ(pb_t3_zsxq_no),
        "non_ml_and_zsxq_ov_yes": summ(pb_non_zsxq_yes),
        "non_ml_and_zsxq_ov_no": summ(pb_non_zsxq_no),
        "non_ml_and_pit_comm_yes": summ(pb_non_comm_yes),
        "non_ml_and_pit_comm_no": summ(pb_non_comm_no),
        "zsxq_after_pre_mentioned_pullback": summ(pb_zsxq_yes),
        "zsxq_after_pre_unmentioned_pullback": summ(pb_zsxq_no),
        "zsxq_mentioned_up3_chase": summ(up_zsxq_yes),
        "zsxq_mentioned_up6_chase": summ(up_zsxq_hi6),
        "examples_pb_zsxq": ex_pb_zsxq,
        "examples_pb_top3_pit_comm": ex_pb_comm,
        "examples_pb_top3_by_amt": ex_pb_top3_amt,
    }
