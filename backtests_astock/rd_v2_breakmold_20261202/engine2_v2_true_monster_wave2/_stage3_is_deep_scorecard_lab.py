#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_is_deep_scorecard_lab.py — STRICTLY IS (2021-2023) Scorecard & Clean-Veto Lab.
1. Separate TRUE poison (减持/立案/退市/违法/监管) from routine `股票交易风险提示`.
2. Inspect 000957 中通客车 & top IS monster winners.
3. Test clean physical gates & <=6-factor integer scorecards across B1/B2/B3/B4/B5 in IS (2021-2023) ONLY.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, DATA, load_hub
from _stage3_deep_is_probe import sim_extra_exits
from _wave2_exits import build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}

# True poison (exclude routine 股票交易风险提示 / 异常波动风险提示 which ALL monsters publish!)
TRUE_TOX_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规)")
TRUE_REG_INC = ("监管函", "关注函", "通报批评", "公开谴责", "立案")
TRUE_REG_EXC = ("回复", "取消", "撤销", "解除", "不予")


def build_true_poison_dict() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    tox_tmp = defaultdict(list)
    reg_tmp = defaultdict(list)
    cninfo_db = DATA / "cninfo_notices_5y_pit.db"
    rtx_parq = DATA / "pit_reg_tox_notices_5y_complete.parquet"

    con = sqlite3.connect(f"file:{cninfo_db}?mode=ro", uri=True)
    for c6, pub_cst, title in con.execute("SELECT sec_code, pub_datetime_cst, title FROM notices"):
        ti_s = str(title or "")
        c6z = str(c6).zfill(6)
        pub_s = str(pub_cst or "")[:19]
        if not pub_s:
            continue
        if TRUE_TOX_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in TRUE_REG_INC) and not any(w in ti_s for w in TRUE_REG_EXC):
            reg_tmp[c6z].append(pub_s)
    con.close()

    rtx = pd.read_parquet(rtx_parq, columns=["sec_code", "pub_datetime_cst", "title"])
    for r in rtx.itertuples(index=False):
        c6z = str(r.sec_code).zfill(6)
        pub_s = str(r.pub_datetime_cst or "")[:19]
        ti_s = str(r.title or "")
        if not pub_s:
            continue
        if TRUE_TOX_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in TRUE_REG_INC) and not any(w in ti_s for w in TRUE_REG_EXC):
            reg_tmp[c6z].append(pub_s)

    return (
        {c6: np.array(sorted(set(lst)), dtype=str) for c6, lst in tox_tmp.items()},
        {c6: np.array(sorted(set(lst)), dtype=str) for c6, lst in reg_tmp.items()},
    )


def _has_in_win(arr: np.ndarray | None, ws: str, cut: str) -> bool:
    if arr is None or len(arr) == 0:
        return False
    i = bisect.bisect_right(arr, cut)
    return i > 0 and str(arr[i - 1])[:10] >= ws


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    # Check 000957 中通客车 raw daily in 2022-05..07
    j_zt = d["c2j"]["000957"]
    print("=== 000957 中通客车 2022-05-13..2022-07-05 ===")
    for ti in np.flatnonzero((dates >= "2022-05-13") & (dates <= "2022-07-05")):
        if d["has_trade"][ti, j_zt]:
            print(f"  {dates[ti]} c={d['adj_close'][ti,j_zt]:.2f} r1={d['ret1'][ti,j_zt]*100:+5.1f}% zt={int(d['is_zt'][ti,j_zt])} str={d['zt_streak'][ti,j_zt]} turn={d['turn_pct'][ti,j_zt]:4.1f}% hr10={d['hr10_pit'][ti,j_zt]*100:+5.1f}% c/ma5={(d['adj_close'][ti,j_zt]/d['ma5'][ti,j_zt]-1)*100:+5.1f}%")
        else:
            print(f"  {dates[ti]} HALTED")

    df = pd.read_parquet(CACHE_DIR / "v2_candidates_10y.parquet")
    df_is = df[(df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    tox_true, reg_true = build_true_poison_dict()

    # Compute true_veto_eod & true_veto_t1
    dt_s = pd.to_datetime(df_is["date"])
    d90 = (dt_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    d10 = (dt_s - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()
    t1_s = pd.to_datetime(df_is["t1_date"])
    t1_d90 = (t1_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    t1_d10 = (t1_s - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()

    tv_eod = np.zeros(len(df_is), dtype=int)
    tv_t1 = np.zeros(len(df_is), dtype=int)
    codes_arr = df_is["code"].to_numpy()
    dates_arr = df_is["date"].to_numpy()
    t1_dates_arr = df_is["t1_date"].to_numpy()
    for i in range(len(df_is)):
        c6 = str(codes_arr[i])
        ta, ra = tox_true.get(c6), reg_true.get(c6)
        tv_eod[i] = int(_has_in_win(ta, d90[i], dates_arr[i] + " 14:55:00") or _has_in_win(ra, d10[i], dates_arr[i] + " 14:55:00"))
        tv_t1[i] = int(_has_in_win(ta, t1_d90[i], t1_dates_arr[i] + " 09:25:00") or _has_in_win(ra, t1_d10[i], t1_dates_arr[i] + " 09:25:00"))
    df_is["true_veto_eod"] = tv_eod
    df_is["true_veto_t1"] = tv_t1
    print(f"\nIS veto_eod==1: {(df_is['veto_eod']==1).sum()} -> true_veto_eod==1: {tv_eod.sum()}")

    # Simulate extra exits on ALL EOD & T1O in IS
    eod_mask = (df_is["b1_eod"] == 1) | (df_is["b2_eod"] == 1) | (df_is["b4_eod"] == 1) | (df_is["b5_eod"] == 1)
    df_eod = sim_extra_exits(sh, df_is[eod_mask].copy(), is_eod=True)
    df_eod["buy_ti"] = df_eod["ti"]

    t1o_mask = (df_is["b3_zt_t1"] == 1) | (df_is["b5_t1"] == 1) | (df_is["b1_t1"] == 1)
    df_t1o = sim_extra_exits(sh, df_is[t1o_mask].copy(), is_eod=False)
    df_t1o["buy_ti"] = df_t1o["t1"]

    # Check true_veto vs old veto on B4 & B1 & B5 in IS!
    print("\n=== True Veto vs Old Veto Comparison in IS (2021-2023) ===")
    for nm, m in [
        ("B4_LowTurn8 (old veto=0)", (df_eod["b4_eod"]==1) & (df_eod["turn_pct_t"]<8.0) & (df_eod["veto_eod"]==0)),
        ("B4_LowTurn8 (true veto=0)", (df_eod["b4_eod"]==1) & (df_eod["turn_pct_t"]<8.0) & (df_eod["true_veto_eod"]==0)),
        ("B4_all (old veto=0)", (df_eod["b4_eod"]==1) & (df_eod["veto_eod"]==0)),
        ("B4_all (true veto=0)", (df_eod["b4_eod"]==1) & (df_eod["true_veto_eod"]==0)),
        ("B1_LowTurn45_Vol025 (old veto=0)", (df_eod["b1_eod"]==1) & (df_eod["turn_pct_t"]<4.5) & (df_eod["vol_ratio_pk"]<0.25) & (df_eod["veto_eod"]==0)),
        ("B1_LowTurn45_Vol025 (true veto=0)", (df_eod["b1_eod"]==1) & (df_eod["turn_pct_t"]<4.5) & (df_eod["vol_ratio_pk"]<0.25) & (df_eod["true_veto_eod"]==0)),
        ("B5_LowTurn5_MA10 (old veto=0)", (df_eod["b5_eod"]==1) & (df_eod["turn_pct_t"]<5.0) & (df_eod["dist_ma10_t"].between(-0.04, 0.03)) & (df_eod["veto_eod"]==0)),
        ("B5_LowTurn5_MA10 (true veto=0)", (df_eod["b5_eod"]==1) & (df_eod["turn_pct_t"]<5.0) & (df_eod["dist_ma10_t"].between(-0.04, 0.03)) & (df_eod["true_veto_eod"]==0)),
    ]:
        ss = df_eod[m]
        print(f"  {nm:36s}: n={len(ss):4d} | T5={ss['ext_X_T5_ret'].mean()*100:+.2f}% | T10={ss['ext_X_T10_ret'].mean()*100:+.2f}% | MA10_G3={ss['ext_X_MA10_G3_ret'].mean()*100:+.2f}%")

    # Now let's test deeper factor interactions & <=6-factor scorecards in IS (true_veto_eod == 0)!
    e0 = df_eod[df_eod["true_veto_eod"] == 0].copy()
    t0 = df_t1o[df_t1o["true_veto_t1"] == 0].copy()

    def eval_cand(sub: pd.DataFrame, nm: str, ex_list: list[tuple[str, str, str]], rk_col: str, bps: int = 30) -> list[dict]:
        if len(sub) < 12:
            return []
        rows = []
        for ex_nm, rc, ec in ex_list:
            ev = eval_d15_v2(sub, rc, ec, rk_col, dates, csi, sh, costs_bps=(bps, 50, 100), periods=IS_PERIOD)["IS_21_23"]
            if ev.get("days", 0) == 0:
                continue
            cb = ev["costs"][f"{bps}bps"]
            c50 = ev["costs"]["50bps"]
            c100 = ev["costs"]["100bps"]
            rows.append({
                "name": nm, "exit": ex_nm, "bps": bps, "n_cand": len(sub), "med_amt": round(float(sub["amt_t_yi"].median()), 2),
                "ew_days": cb["ew_days"], "ew_mean": cb["ew_mean_pct"], "ew_wr": cb["ew_wr_pct"],
                "ew_mult": cb["ew_mult"], "ew_ex3": cb["ew_ex3_mult"],
                "s1_n": cb["s1"]["n"], "s1_mean": cb["s1"]["mean_pct"], "s1_wr": cb["s1"]["wr_pct"], "s1_plr": cb["s1"]["plr"],
                "s1_mult": cb["s1"]["mult"], "s1_ex3": cb["s1"]["ex3_mult"], "s1_mdd": cb["s1"]["mdd_pct"], "s1_hold": cb["s1"]["avg_hold"],
                "s2_mult": cb["s2"]["mult"], "s2_ex3": cb["s2"]["ex3_mult"],
                "s1_50": c50["s1"]["mult"], "s1_100": c100["s1"]["mult"], "ew_100": c100["ew_mult"],
            })
        return rows

    ex_eod = [
        ("X_T5", "ext_X_T5_ret", "ext_X_T5_ex"),
        ("X_T10", "ext_X_T10_ret", "ext_X_T10_ex"),
        ("X_MA10_G3", "ext_X_MA10_G3_ret", "ext_X_MA10_G3_ex"),
        ("X_ASYM_V2", "ext_X_ASYM_V2_ret", "ext_X_ASYM_V2_ex"),
        ("X_TP15", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("X_TP25", "eod_X_TP25_ret", "eod_X_TP25_ex"),
    ]

    # Family A: Press-Abnormal Restart (B4) — inspect factor splits inside B4!
    print("\n=== Factor Splits inside B4_EOD (n=1165, true_veto=0) ===")
    b4 = e0[e0["b4_eod"] == 1].copy()
    for lbl, m in [
        ("all", pd.Series(True, index=b4.index)),
        ("turn < 10%", b4["turn_pct_t"] < 10.0),
        ("turn < 8%", b4["turn_pct_t"] < 8.0),
        ("turn < 6%", b4["turn_pct_t"] < 6.0),
        ("vol_ratio < 0.40", b4["vol_ratio_pk"] < 0.40),
        ("dist_ma20 <= 0.05", b4["dist_ma20_t"] <= 0.05),
        ("hr10_t >= 0.45", b4["hr10_t"] >= 0.45),
        ("no_lhasa (max<0.15)", b4["lhb_lhasa_max_eod"] < 0.15),
        ("sw2_ex5 < 0.03 (not overheated)", b4["sw2_ex5_t"] < 0.03),
        ("mkt_ew_ret >= 0.0", b4["mkt_ew_ret_t"] >= 0.0),
        ("is_20 == 0", b4["is_20"] == 0),
        ("turn<10 & hr10>=0.35 & no_lh<0.20", (b4["turn_pct_t"]<10.0) & (b4["hr10_t"]>=0.35) & (b4["lhb_lhasa_max_eod"]<0.20)),
        ("turn<8 & is_20==0", (b4["turn_pct_t"]<8.0) & (b4["is_20"]==0)),
        ("turn<10 & dist_ma20<=0.08 & is_20==0", (b4["turn_pct_t"]<10.0) & (b4["dist_ma20_t"]<=0.08) & (b4["is_20"]==0)),
    ]:
        ss = b4[m]
        if len(ss) < 15:
            continue
        print(f"  {lbl:36s}: n={len(ss):4d} | T5={ss['ext_X_T5_ret'].mean()*100:+.2f}% | T10={ss['ext_X_T10_ret'].mean()*100:+.2f}% | MA10G3={ss['ext_X_MA10_G3_ret'].mean()*100:+.2f}% | TP15={ss['eod_X_TP15_ret'].mean()*100:+.2f}%")

    # Family B: B5_EOD / B1_EOD Big-Cap / Low-Turnover / Dry-Volume / Cool Scorecard!
    # Design clean <=6-factor integer scorecards purely from IS structural ICs:
    # 1) SC_EOD_COOL (on B1 | B2 | B4 | B5 EOD pool, true_veto=0):
    sc_eod = np.zeros(len(e0), dtype=np.int32)
    sc_eod += np.where(e0["turn_pct_t"] < 4.5, 2, np.where(e0["turn_pct_t"] < 7.0, 1, np.where(e0["turn_pct_t"] >= 15.0, -2, 0)))
    sc_eod += np.where(e0["vol_ratio_pk"] < 0.22, 2, np.where(e0["vol_ratio_pk"] < 0.32, 1, np.where(e0["vol_ratio_pk"] >= 0.60, -2, 0)))
    sc_eod += np.where(e0["dist_ma20_t"] <= 0.03, 1, np.where(e0["dist_ma20_t"] >= 0.15, -2, 0))
    sc_eod += np.where(e0["hr10_t"] >= 0.50, 1, np.where(e0["hr10_t"] < 0.20, -2, 0))
    sc_eod += np.where(e0["lhb_lhasa_max_eod"] < 0.10, 1, np.where(e0["lhb_lhasa_max_eod"] >= 0.25, -2, 0))
    sc_eod += np.where(e0["mkt_ew_ret_t"] >= 0.002, 1, np.where(e0["mkt_ew_ret_t"] <= -0.01, -2, 0))
    e0["sc_cool"] = sc_eod

    # 2) SC_B4_PRESS (6 factors for B4 Press-Abnormal Restart):
    sc_b4 = np.zeros(len(b4), dtype=np.int32)
    sc_b4 += np.where(b4["turn_pct_t"] < 6.0, 2, np.where(b4["turn_pct_t"] < 10.0, 1, np.where(b4["turn_pct_t"] >= 16.0, -2, 0)))
    sc_b4 += np.where(b4["vol_ratio_pk"] < 0.35, 1, np.where(b4["vol_ratio_pk"] >= 0.70, -1, 0))
    sc_b4 += np.where(b4["dist_ma20_t"] <= 0.06, 1, np.where(b4["dist_ma20_t"] >= 0.20, -2, 0))
    sc_b4 += np.where(b4["hr10_t"] >= 0.45, 1, 0)
    sc_b4 += np.where(b4["lhb_lhasa_max_eod"] < 0.15, 1, np.where(b4["lhb_lhasa_max_eod"] >= 0.25, -2, 0))
    sc_b4 += np.where(b4["mkt_ew_ret_t"] >= 0.0, 1, np.where(b4["mkt_ew_ret_t"] <= -0.01, -2, 0))
    b4["sc_b4"] = sc_b4

    # 3) SC_BIGCAP_DIP (6 factors on m_big_capacity & (b1_eod | b5_eod)):
    bc_sub = e0[(e0["m_big_capacity"] == 1) & ((e0["b1_eod"] == 1) | (e0["b5_eod"] == 1))].copy()
    sc_bc = np.zeros(len(bc_sub), dtype=np.int32)
    sc_bc += np.where(bc_sub["turn_pct_t"] < 4.5, 2, np.where(bc_sub["turn_pct_t"] < 7.0, 1, np.where(bc_sub["turn_pct_t"] >= 15.0, -2, 0)))
    sc_bc += np.where(bc_sub["vol_ratio_pk"] < 0.22, 2, np.where(bc_sub["vol_ratio_pk"] < 0.32, 1, np.where(bc_sub["vol_ratio_pk"] >= 0.60, -2, 0)))
    sc_bc += np.where(bc_sub["dist_ma10_t"].between(-0.05, 0.02), 1, np.where(bc_sub["dist_ma10_t"] > 0.08, -2, 0))
    sc_bc += np.where(bc_sub["hr10_t"] >= 0.50, 1, np.where(bc_sub["hr10_t"] < 0.20, -2, 0))
    sc_bc += np.where(bc_sub["lhb_lhasa_max_eod"] < 0.10, 1, np.where(bc_sub["lhb_lhasa_max_eod"] >= 0.25, -2, 0))
    sc_bc += np.where(bc_sub["is_20"] == 0, 1, 0)
    bc_sub["sc_bc"] = sc_bc

    all_rows = []
    for thr in [5, 6, 7]:
        all_rows.extend(eval_cand(e0[e0["sc_cool"] >= thr], f"SC_EOD_COOL>={thr}", ex_eod, "sc_cool", 30))
        all_rows.extend(eval_cand(e0[(e0["sc_cool"] >= thr) & (e0["is_20"] == 0)], f"SC_EOD_COOL_10cm>={thr}", ex_eod, "sc_cool", 30))
        all_rows.extend(eval_cand(bc_sub[bc_sub["sc_bc"] >= thr], f"SC_BIGCAP_DIP>={thr}", ex_eod, "sc_bc", 30))
    for thr in [2, 3, 4, 5]:
        all_rows.extend(eval_cand(b4[b4["sc_b4"] >= thr], f"SC_B4_PRESS>={thr}", ex_eod, "sc_b4", 30))

    # Also test deduplicated "first signal per wave" (w_days first trigger within 10d per stock) on SC_EOD_COOL & SC_B4!
    res_df = pd.DataFrame(all_rows)
    print("\n=== Top 30 Scorecards in IS (2021-2023) sorted by ew_ex3 & s1_ex3 ===")
    top = res_df[res_df["ew_days"] >= 20].sort_values(["ew_ex3", "s1_ex3"], ascending=[False, False]).head(30)
    print(top[["name", "exit", "n_cand", "med_amt", "ew_days", "ew_mean", "ew_wr", "ew_mult", "ew_ex3", "s1_n", "s1_mean", "s1_wr", "s1_mult", "s1_ex3", "s1_mdd", "s1_hold", "s1_100", "ew_100"]].to_string(index=False))

    print("\n=== Top 25 Scorecards in IS (2021-2023) sorted by s1_ex3 ===")
    top_s1 = res_df[res_df["s1_n"] >= 20].sort_values(["s1_ex3", "s1_mult"], ascending=[False, False]).head(25)
    print(top_s1[["name", "exit", "n_cand", "med_amt", "ew_days", "ew_mean", "ew_wr", "ew_mult", "ew_ex3", "s1_n", "s1_mean", "s1_wr", "s1_mult", "s1_ex3", "s1_mdd", "s1_hold", "s2_mult", "s1_50", "s1_100"]].to_string(index=False))


if __name__ == "__main__":
    main()
