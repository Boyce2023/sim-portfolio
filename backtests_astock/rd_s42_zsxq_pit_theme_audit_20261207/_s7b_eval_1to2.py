#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s7b_eval_1to2.py — Full pre-filter 5Y + TF 1to2 taxonomy replacement (Old vs Upgraded KPL)."""
from __future__ import annotations

import bisect
import datetime
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _s7b_common import AUDIT_DIR, CUTOFF, SIM
from _s7b_kpl_trackers import PIONEER_RE, norm_term

UPG_DIR = SIM / "backtests_astock/clean_3strategies_mutual_upgrade_20261117"
OUT_MOD = SIM / "output/six_strategies_v20_upgrade_20261124/partA_10cm_upgrades"
V25_AUD = AUDIT_DIR
SCRIPTS_DIR = SIM / "scripts"
S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
V25_RED_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
V25_SORT_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
LAD_S41_DIR = SIM / "backtests_astock/rd_s41_astock2_absorption_audit_20261204"
P3_V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"

for _p in (UPG_DIR, OUT_MOD, SCRIPTS_DIR, S42_LAD_DIR, V25_RED_DIR, V25_SORT_DIR, DEEP_DIR, V25_AUD, LAD_S41_DIR, P3_V22_DIR, W2_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import upgrade_1to2_pit as u12  # noqa: E402
import mod_common as mc  # noqa: E402
import fast_1to2_today as f12  # noqa: E402
import replay_helpers as rh  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402

HARD_TECH_12_RE = re.compile(
    r"(?:机器人|减速器|工业母机|芯片|半导体|光通信|算力|人工智能|AI|软件|信创|华为|消费电子|PCB|通信|数据|数字|智能驾驶|无人驾驶)"
)


def prepare_1to2_invariant(end_dt: str = "2026-11-11", sim_end_dt: str = "2026-11-16") -> dict[str, Any]:
    """Load all KPL-invariant 1to2 raw data (signal cutoff <= end_dt, exit bars <= sim_end_dt)."""
    df_d, all_dts, zt_cnt_map, dt_cnt_map, seal_rate_map, promo_ma5_map = u12.load_full_prices_pit(sim_end_dt)
    df_d["adjf"] = np.where((df_d["close"] > 0) & df_d["adj_close"].notna() & (df_d["adj_close"] > 0), df_d["adj_close"] / df_d["close"], 1.0)
    g = df_d.groupby("c6", sort=False)
    prev_c_adj = g["close"].shift(1) * g["adjf"].shift(1) / df_d["adjf"]
    dt_px_exact = np.floor(prev_c_adj * 0.90 * 100.0 + 0.5) / 100.0
    df_d["is_dt_exact"] = (df_d["close"] <= dt_px_exact + 0.005) & (prev_c_adj > 0)
    df_d["is_yz_dt_exact"] = df_d["is_dt_exact"] & (df_d["open"] <= dt_px_exact + 0.005) & (df_d["high"] <= dt_px_exact + 0.005)
    dt_to_idx = {d: i for i, d in enumerate(all_dts)}

    price_lookup = {
        (r.c6, r.dt_str): (r.open, r.high, r.low, r.close, r.zt_price, r.dt_price, r.is_zt, r.is_yizi_dt)
        for r in df_d[["c6", "dt_str", "open", "high", "low", "close", "zt_price", "dt_price", "is_zt", "is_yizi_dt"]].itertuples(index=False)
    }
    amt_lookup = {(r.c6, r.dt_str): float(r.amount) for r in df_d[["c6", "dt_str", "amount"]].itertuples(index=False) if pd.notna(r.amount)}

    fb = df_d[df_d["is_first_board"] & (~df_d["is_yizi"]) & (df_d["dt_str"] >= "2021-01-04") & (df_d["d2_dt"].fillna("9999") <= end_dt)].copy()
    fb["c6"] = fb["ticker"].astype(str).str[:6]
    c6_set = set(fb["c6"].unique())
    by_c = {c6: grp[["dt_str", "open", "high", "close", "adjf", "is_dt_exact", "is_yz_dt_exact"]].reset_index(drop=True) for c6, grp in df_d[df_d["c6"].isin(c6_set) & (df_d["dt_str"] >= "2021-09-01")].groupby("c6")}
    dmap = {(r.c6, r.dt_str): r for r in df_d[df_d["c6"].isin(c6_set) & (df_d["dt_str"] >= "2021-09-01")][["c6", "dt_str", "open", "close", "adjf", "zt_price", "is_dt_exact", "is_yz_dt_exact"]].itertuples(index=False)}
    adj_close_map = {(r.c6, r.dt_str): (float(r.adj_close) if pd.notna(r.adj_close) and float(r.adj_close) > 0 else float(r.close), float(r.adjf)) for r in df_d[df_d["c6"].isin(c6_set) & (df_d["dt_str"] >= "2021-09-01")][["c6", "dt_str", "close", "adj_close", "adjf"]].itertuples(index=False)}

    notice_by_c6 = defaultdict(list)
    con_n = sqlite3.connect(f"file:{u12.DB_NOTICES_PATH}?mode=ro", uri=True)
    for sc, pdt, adt, title in con_n.execute(
        "SELECT sec_code, pub_datetime_cst, trade_date_avail, title FROM notices WHERE pub_datetime_cst >= '2020-12-25' AND pub_datetime_cst <= ?",
        (f"{end_dt} 09:25:00",),
    ):
        c6 = str(sc)[:6].zfill(6)
        if c6 in c6_set and pdt:
            ts = str(title or "")
            is_neg = bool(u12.NEG_NOTICE_PAT.search(ts)) or bool(u12.BAD_NOTICE_PAT.search(ts))
            fl = (False, False, False, bool(u12.EARN_NOTICE_PAT.search(ts)), True) if is_neg else (
                bool(u12.HARD_NOTICE_ORIG_PAT.search(ts)), bool(u12.HARD_NOTICE_PAT.search(ts)),
                bool(u12.MA_NOTICE_PAT.search(ts)), bool(u12.EARN_NOTICE_PAT.search(ts)), False,
            )
            if any(fl):
                notice_by_c6[c6].append((str(pdt), str(adt or ""), fl))
    con_n.close()
    df_tox = pd.read_parquet(u12.PARQUET_TOX_PATH)
    df_tox = df_tox[df_tox["pub_datetime_cst"].astype(str) <= f"{end_dt} 09:25:00"]
    for sc, pdt, ts in df_tox[["sec_code", "pub_datetime_cst", "title"]].itertuples(index=False):
        c6 = str(sc)[:6].zfill(6)
        if c6 in c6_set and pdt and (u12.NEG_NOTICE_PAT.search(str(ts or "")) or u12.BAD_NOTICE_PAT.search(str(ts or "")) or "澄清" in str(ts or "")):
            notice_by_c6[c6].append((str(pdt), "", (False, False, False, bool(u12.EARN_NOTICE_PAT.search(str(ts or ""))), True)))
    for c6 in notice_by_c6:
        notice_by_c6[c6].sort(key=lambda x: x[0])

    df_csrc = pd.read_csv(u12.CSV_CSRC_PIT_PATH)
    df_csrc["c6"] = df_csrc["sec_code"].astype(str).str.zfill(6)
    csrc_lu = defaultdict(list)
    for r in df_csrc[["c6", "start_date", "end_date", "industry"]].itertuples(index=False):
        if str(r.start_date) <= end_dt:
            csrc_lu[r.c6].append((str(r.start_date), str(r.end_date), str(r.industry) if pd.notna(r.industry) else ""))

    con_tp = sqlite3.connect(f"file:{u12.DB_TAPE_PATH}?mode=ro", uri=True)
    tape_df = pd.read_sql_query("SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count FROM zt_micro_tape WHERE trade_date <= ?", con_tp, params=(end_dt,)).drop_duplicates(["trade_date", "sec_code"])
    con_tp.close()
    tape_map = {(r.trade_date, str(r.sec_code).zfill(6)): (r.first_seal_time, r.seal_amount, r.open_board_count) for r in tape_df.itertuples(index=False)}

    con_ir = sqlite3.connect(f"file:{u12.DB_IR_QA_PATH}?mode=ro", uri=True)
    ir_df = pd.read_sql_query("SELECT sec_code, pub_datetime_cst FROM ir_qa WHERE pub_datetime_cst IS NOT NULL AND pub_datetime_cst <= ?", con_ir, params=(f"{end_dt} 09:25:00",))
    con_ir.close()
    ir_df["c6"] = ir_df["sec_code"].astype(str).str.zfill(6)
    ir_grp = ir_df.groupby("c6")["pub_datetime_cst"].apply(lambda s: np.sort(s.unique())).to_dict()

    con_xq = sqlite3.connect(f"file:{u12.DB_XUEQIU_PATH}?mode=ro", uri=True)
    xq_df = pd.read_sql_query("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2021-01-01' AND created_time_str <= ?", con_xq, params=(f"{end_dt} 09:25:00",))
    con_xq.close()
    xq_df["c6"] = xq_df["symbol"].astype(str).str[:6].str.zfill(6)
    xq_by_c6 = {c6: np.sort(g["created_time_str"].astype(str).to_numpy()) for c6, g in xq_df.groupby("c6")}

    lb = pd.read_parquet(u12.LHB_BUY_PATH, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME"])
    lb["dt_str"] = lb["TRADE_DATE"].astype(str).str[:10]
    lb["c6"] = lb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lb = lb[(lb["dt_str"] >= "2021-01-01") & (lb["dt_str"] <= end_dt)].drop_duplicates(["dt_str", "c6", "OPERATEDEPT_NAME"])
    lhb_map = {}
    for (dt_l, c6_l), grp in lb.groupby(["dt_str", "c6"], sort=False):
        sts = grp["OPERATEDEPT_NAME"].astype(str).tolist()
        lhb_map[(dt_l, c6_l)] = (1, sum(1 for s in sts if "拉萨" in s), int(any(u12.SURF_YZ_PURE.search(s) for s in sts)))

    df_5m = pd.read_parquet(u12.PARQUET_5M_PATH)
    df_5m = df_5m[df_5m["date"].astype(str) <= sim_end_dt].copy()
    df_5m["hhmm_int"] = df_5m["hhmm"].astype(int)
    df_5m.sort_values(["c6", "date", "hhmm_int"], inplace=True)
    bars_5m_map = {(c6, dt): grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy() for (c6, dt), grp in df_5m.groupby(["c6", "date"], sort=False)}
    fb20_dates = {d for d, c in mc.build_fb20_cln_dates_pit("2026-12-03").items() if c >= 2}

    return {
        "end_dt": end_dt, "sim_end_dt": sim_end_dt, "all_dts": all_dts, "dt_to_idx": dt_to_idx, "df_d_u12": df_d,
        "zt_cnt_map": zt_cnt_map, "dt_cnt_map": dt_cnt_map, "seal_rate_map": seal_rate_map, "promo_ma5_map": promo_ma5_map,
        "price_lookup": price_lookup, "amt_lookup": amt_lookup, "fb": fb, "by_c": by_c, "dmap": dmap, "adj_close_map": adj_close_map,
        "notice_by_c6": notice_by_c6, "csrc_lu": csrc_lu, "tape_df": tape_df, "tape_map": tape_map,
        "ir_grp": ir_grp, "xq_by_c6": xq_by_c6, "lhb_map": lhb_map, "bars_5m_map": bars_5m_map, "fb20_dates": fb20_dates,
    }


def _get_csrc_strict(csrc_lu: dict, c6_val: str, dt_val: str) -> str:
    ivs = [x for x in csrc_lu.get(c6_val, []) if x[0] <= dt_val]
    if not ivs:
        return ""
    for s, e, ind in ivs:
        if s <= dt_val <= e:
            return ind
    return ivs[-1][2]


def _default_ti() -> dict[str, Any]:
    return {
        "name": "", "plate": "其他", "r_short": "其他", "rk_o": 99, "t_score_o": 95.0, "gap_o": 0.0,
        "rk_c": 99, "t_score_c": 95.0, "gap_c": 0.0, "p_elo": 100.0, "s_elo": 100.0, "p_sz": 1,
        "n_yizi": 0, "has_new": False, "own_new": False, "spark": 0.0, "has_2b_lead": False,
        "is_ma": False, "is_tech_o": False, "is_tech_c": False, "is_earn": False,
        "is_event_basket": False, "is_broad_ind": False, "sub_cluster_cnt": 1, "is_dying_pulse": False,
    }


def _build_hist_fb_table(inv: dict[str, Any], tr12: dict[str, Any]) -> pd.DataFrame:
    end_dt = inv["end_dt"]
    fb = inv["fb"]
    st5 = tr12["stock_theme_5y"]
    pwh = tr12["pioneer_word_history"]
    notice_by_c6 = inv["notice_by_c6"]
    seal_m, dt_m, zt_m, pr_m = inv["seal_rate_map"], inv["dt_cnt_map"], inv["zt_cnt_map"], inv["promo_ma5_map"]

    cols = [
        "c6", "dt_str", "d2_dt", "mcap", "amount", "f_dd20_d0", "f_dd60_d0", "f_pos20_d0",
        "f_d0_pct", "f_ret_pre10", "to", "f_d1_vol_ratio", "f_zt_cnt_pre20", "f_break60", "close", "d1_seal_tightness",
    ]
    rows_meta = []
    for r in fb[cols].itertuples(index=False):
        c6, d1 = r.c6, r.dt_str
        d2 = r.d2_dt if (pd.notna(r.d2_dt) and r.d2_dt <= end_dt) else end_dt
        ti = st5.get((d1, c6)) or _default_ti()
        start_cut = (datetime.date.fromisoformat(d1) - datetime.timedelta(days=4)).isoformat()
        end_cut = f"{d2} 09:25:00"
        nh_c = n_ma = n_earn = n_bad = False
        nlist = notice_by_c6.get(c6)
        if nlist:
            lo = bisect.bisect_left(nlist, (start_cut, "", ()))
            for idx_n in range(lo, len(nlist)):
                pdt, adt, fl = nlist[idx_n]
                if pdt >= end_cut:
                    break
                if adt and adt > d2:
                    continue
                nh_c |= fl[1]; n_ma |= fl[2]; n_earn |= fl[3]; n_bad |= fl[4]
        if n_bad:
            nh_c = False; n_ma = False

        is_st = ("ST" in ti["name"].upper()) or ("退" in ti["name"])
        is_ma_f = bool(ti["is_ma"] or n_ma)
        is_earn_f = bool(ti["is_earn"] or n_earn)
        rk_c, p_sz = ti["rk_c"], ti["p_sz"]
        sp_d = (
            (28 if rk_c == 1 else (16 if rk_c == 2 else (8 if rk_c == 3 else 0)))
            + (18 if p_sz >= 4 else (10 if p_sz >= 2 else -15))
            + (12 if ti["has_new"] else 0) + (8 if ti["own_new"] else 0) + (10 if ti["spark"] > 0 else 0)
            + (18 if nh_c else 0) + (18 if is_ma_f else 0) + (12 if ti["is_tech_c"] else 0)
            + (12 if ti["gap_c"] >= 20.0 else 0)
            + float(np.clip((ti["t_score_c"] - 100.0) * 0.25, 0.0, 25.0))
            + float(np.clip((ti["s_elo"] - 100.0) * 0.35, -10.0, 18.0))
        )
        mcap = float(r.mcap) if pd.notna(r.mcap) else 50.0
        amt = float(r.amount) if pd.notna(r.amount) else 2e8
        dd20 = float(r.f_dd20_d0) if pd.notna(r.f_dd20_d0) else 0.90
        dd60 = float(r.f_dd60_d0) if pd.notna(r.f_dd60_d0) else 0.85
        pos20 = float(r.f_pos20_d0) if pd.notna(r.f_pos20_d0) else 0.50
        d0_p = float(r.f_d0_pct) if pd.notna(r.f_d0_pct) else 0.0
        r10 = float(r.f_ret_pre10) if pd.notna(r.f_ret_pre10) else 0.0
        to = float(r.to) if pd.notna(r.to) else 8.0
        vr = float(r.f_d1_vol_ratio) if pd.notna(r.f_d1_vol_ratio) else 1.5
        zt20 = int(r.f_zt_cnt_pre20) if pd.notna(r.f_zt_cnt_pre20) else 0
        brk60 = int(r.f_break60)
        sr, dtc, ztc, p5 = seal_m.get(d1, 0.55), dt_m.get(d1, 5), zt_m.get(d1, 50), pr_m.get(d1, 0.20)
        sc_o = (
            (28 if 60 <= mcap <= 155 else (10 if 40 <= mcap < 60 else (-20 if mcap < 35 else 0)))
            + (18 if 2.2e8 <= amt <= 15e8 else (-25 if amt < 1.8e8 else -10))
            + (42 if dd20 <= 0.82 else (32 if dd20 <= 0.86 else (18 if dd20 <= 0.90 else (-40 if dd20 > 0.95 else 0))))
            + (18 if dd60 <= 0.76 else (10 if dd60 <= 0.82 else (-15 if dd60 > 0.92 else 0)))
            + (22 if (zt20 >= 1 and dd20 <= 0.86) else (-20 if (zt20 >= 1 and dd20 > 0.92) else 0))
            + (25 if pos20 <= 0.30 else (12 if pos20 <= 0.45 else (-35 if pos20 > 0.75 else 0)))
            + (25 if d0_p <= -0.010 else (15 if d0_p <= 0.005 else (-35 if d0_p > 0.030 else 0)))
            + (15 if r10 <= 0.05 else (-35 if r10 > 0.18 else 0))
            + (15 if to <= 9.0 else (8 if to <= 15.0 else (-25 if to > 18.0 else 0)))
            + (15 if vr <= 1.75 else (-15 if vr > 2.3 else 0))
            + (18 if sr < 0.64 else (-25 if sr >= 0.72 else 0))
            + (12 if dtc <= 6 else (-15 if dtc >= 15 else 0)) + (12 if ztc >= 45 else (-18 if ztc < 35 else 0))
        )
        cb60 = (brk60 == 1) and (r10 <= 0.08) and (zt20 == 0) and (to <= 14.0)
        sq_d = (sc_o - (42 if dd20 <= 0.82 else (32 if dd20 <= 0.86 else (18 if dd20 <= 0.90 else (-40 if dd20 > 0.95 else 0))))
                - (18 if dd60 <= 0.76 else (10 if dd60 <= 0.82 else (-15 if dd60 > 0.92 else 0)))
                - (22 if (zt20 >= 1 and dd20 <= 0.86) else (-20 if (zt20 >= 1 and dd20 > 0.92) else 0))
                - (25 if pos20 <= 0.30 else (12 if pos20 <= 0.45 else (-35 if pos20 > 0.75 else 0))) + 24) if cb60 else sc_o
        gate_ok = bool((not is_st) and (not is_earn_f) and (not n_bad) and (18.0 <= mcap <= 220.0) and (to <= 20.0) and (not (zt20 >= 4 and pos20 > 0.38)) and (r.close <= 60.0))
        is_pio = False
        for m in PIONEER_RE.finditer(f"{ti.get('r_short', '')} {ti.get('name', '')}"):
            w = norm_term(m.group(0))
            if w in pwh and (1 <= sum(1 for ds in pwh[w] if ds <= d1) <= 3):
                is_pio = True
                break
        rows_meta.append({
            "name": ti["name"], "plate": ti["plate"], "r_short": ti["r_short"], "p_elo": ti["p_elo"], "s_elo": ti["s_elo"],
            "p_sz": ti["p_sz"], "has_new_term": ti["has_new"], "own_new_term": ti["own_new"], "spark_bonus": ti["spark"],
            "is_ma": is_ma_f, "notice_hard": nh_c, "notice_bad": n_bad, "clean_brk60": int(cb60), "gate_ok": gate_ok,
            "s_prior_dual": round(sp_d, 2), "s_q_base_dual": round(sq_d, 2), "has_2b_lead": ti.get("has_2b_lead", False),
            "mkt_zt_cnt": ztc, "mkt_dt_cnt": dtc, "mkt_seal_rate": sr, "mkt_promo_ma5": p5,
            "tot_thr": 255.0 if sr > 0.75 else 230.0, "is_pioneer_word": is_pio,
            "is_event_basket": ti["is_event_basket"], "is_broad_ind": ti["is_broad_ind"],
            "sub_cluster_cnt": ti["sub_cluster_cnt"], "is_dying_pulse": ti["is_dying_pulse"],
        })
    fb_all = pd.concat([fb, pd.DataFrame(rows_meta, index=fb.index)], axis=1)
    hf = fb_all[fb_all["d2_dt"].notna() & (fb_all["d2_dt"] <= end_dt)].copy().reset_index(drop=True)
    hf = u12.compute_purifier_auction_scores_pit(hf)
    hf["gap_days"] = (pd.to_datetime(hf["d2_dt"]) - pd.to_datetime(hf["dt_str"])).dt.days
    hf["c6"] = hf["ticker"].astype(str).str[:6]
    return hf


def _attach_invariant_hist(hf: pd.DataFrame, inv: dict[str, Any]) -> pd.DataFrame:
    hf["csrc_ind"] = [_get_csrc_strict(inv["csrc_lu"], c6, d2) for c6, d2 in zip(hf["c6"], hf["d2_dt"])]
    hf = hf.merge(inv["tape_df"], left_on=["dt_str", "c6"], right_on=["trade_date", "sec_code"], how="left")
    ir_grp, xq_by_c6, lhb_map = inv["ir_grp"], inv["xq_by_c6"], inv["lhb_map"]
    ir_7d = np.zeros(len(hf), dtype=bool)
    xq_d2 = np.zeros(len(hf), dtype=int)
    for i, (c6, d1, d2) in enumerate(zip(hf["c6"], hf["dt_str"], hf["d2_dt"])):
        arr_ir = ir_grp.get(c6)
        if arr_ir is not None:
            pos = np.searchsorted(arr_ir, f"{d2} 09:25:00", side="left")
            if pos > 0 and 0 <= (pd.Timestamp(d2) - pd.Timestamp(str(arr_ir[pos - 1])[:10])).days <= 8:
                ir_7d[i] = True
        arr_xq = xq_by_c6.get(c6)
        if arr_xq is not None:
            xq_d2[i] = int(np.searchsorted(arr_xq, f"{d2} 09:25:00", side="left") - np.searchsorted(arr_xq, f"{d1} 00:00:00", side="left"))
    hf["has_ir_pit"] = ir_7d
    hf["xq_pre_d2"] = xq_d2
    hf["lhb_lh_cnt_d1"] = [lhb_map.get((d1, c6), (0, 0, 0))[1] for d1, c6 in zip(hf["dt_str"], hf["c6"])]
    hf["surf_yz_d1"] = [lhb_map.get((d1, c6), (0, 0, 0))[2] for d1, c6 in zip(hf["dt_str"], hf["c6"])]
    return hf


def _score_hist_v20(hf: pd.DataFrame, tr12: dict[str, Any], fb20_dates: set[str]) -> pd.DataFrame:
    valid_plate = hf[(hf["plate"] != "其他") & (~hf["is_event_basket"])]
    pg = valid_plate.groupby(["d2_dt", "plate"], as_index=False).agg(p_sz_max=("p_sz", "max"), p_theme_med=("s_prior_dual", "median"))
    pg_m = pg[pg["p_sz_max"] >= 2].copy()
    pg_m["rk_theme"] = pg_m.groupby("d2_dt")["p_theme_med"].rank(ascending=False, method="min")
    hf = hf.merge(pg_m[["d2_dt", "plate", "rk_theme"]], on=["d2_dt", "plate"], how="left")

    seal_time = hf["first_seal_time"].fillna("99:99:99")
    open_cnt = hf["open_board_count"].fillna(0)
    dd20 = hf["f_dd20_d0"].fillna(0.90).to_numpy()
    clean_brk60 = hf["clean_brk60"].to_numpy() == 1
    is_gran = hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"] | (hf["sub_cluster_cnt"] >= 2)
    bon_sp = np.where(is_gran, 15.0, 0.0) + np.where(hf["s_elo"] >= 105.0, 10.0, np.where(hf["s_elo"] <= 95.0, -10.0, 0.0))
    common_ok = (hf["is_buyable_open"] & (~hf["nuclear_halt"]) & (~hf["promo_freeze"])).to_numpy()
    pass_l1, pass_l2 = (~hf["is_event_basket"]).to_numpy(), (~hf["is_dying_pulse"]).to_numpy()
    pass_l3 = ((hf["plate_fb_cnt"] <= 1) | ((hf["plate_peers_open_avg"] >= -0.010) & ((hf["plate_d2_open_avg"] >= -0.005) | (hf["plate_high_open_cnt"] >= 2)))).to_numpy()
    pass_ac = (~(hf["p_sz"] > 35) & (~hf["notice_bad"])).to_numpy()
    wk_mask = (hf["gap_days"] >= 3).to_numpy()
    thr_vec = np.where(hf["mkt_seal_rate"].to_numpy() > 0.75, 329.8, 304.8)
    f3_bon = np.where(hf["notice_bad"].to_numpy(), -35.0, 0.0)
    hf["s_prior_wk"] = hf["s_prior_dual"] + bon_sp + np.where(wk_mask, 10.0, 0.0) + f3_bon

    in_win = common_ok & ((wk_mask & hf["d2_o_pct"].between(0.020, 0.088).to_numpy()) | ((~wk_mask) & hf["d2_o_pct"].between(0.022, 0.078).to_numpy()))
    is_fl = hf["d2_is_yizi"].to_numpy() | ((~wk_mask) & (hf["d2_o_pct"].to_numpy() > 0.078)) | (wk_mask & (hf["d2_o_pct"].to_numpy() > 0.088))
    hf["_is_fl"] = is_fl.astype(int)
    hf["front_lock_cnt"] = hf.groupby(["d2_dt", "plate"])["_is_fl"].transform("sum")
    hf["mkt_yizi_cnt"] = hf.groupby("d2_dt")["d2_is_yizi"].transform("sum").fillna(0).astype(int)
    hf["_tbo"] = np.where(in_win, hf["d2_o_pct"], -9.99)
    hf["true_buy_rk"] = hf.groupby(["d2_dt", "plate"])["_tbo"].rank(ascending=False, method="min")

    has_sub = (hf["p_sz"] >= 8) & (hf["r_short"] != hf["plate"]) & (hf["r_short"] != "其他") & (hf["r_short"] != "")
    orig_rk_b = np.where(hf["buyable_plate_rk"] == 1, 35.0, np.where(has_sub & (hf["subbranch_rk"] == 1), 24.0, np.where(hf["buyable_plate_rk"] == 2, 8.0, -25.0)))
    true_rk_b = np.where(hf["true_buy_rk"] == 1, 35.0, np.where(has_sub & (hf["subbranch_rk"] == 1), 24.0, np.where(hf["true_buy_rk"] == 2, 8.0, -25.0)))
    rk_fix = true_rk_b - orig_rk_b
    pass_nd = (~((hf["p_sz"] >= 2) & (hf["true_buy_rk"] >= 3))).to_numpy() & (~((hf["plate_d2_yizi_cnt"] >= 1) & (hf["d1_seal_tightness"] < 15.0))).to_numpy()

    is_ht = hf["plate"].astype(str).str.contains(HARD_TECH_12_RE, regex=True).to_numpy()
    has_mh = (hf["notice_hard"] | hf["is_ma"]).to_numpy()
    is_out = np.array([ht and (str(c)[:3] in u12.CSRC_PURE_OUTSIDER) and (not hm) for ht, c, hm in zip(is_ht, hf["csrc_ind"], has_mh)], dtype=bool)
    name_sub20 = np.where(is_out, -20.0, 0.0)
    flc, tbrk, myz = hf["front_lock_cnt"].to_numpy(), hf["true_buy_rk"].to_numpy(), hf["mkt_yizi_cnt"].to_numpy()
    is_sw = ((hf["rk_theme"] == 1) & (hf["p_sz"] >= 8) & (tbrk == 1)).to_numpy()
    y_v17 = np.select(
        [(flc == 1) & (tbrk == 1) & np.isin(myz, [1, 2]), (flc == 1) & (tbrk == 1), (flc == 1) & (tbrk >= 2),
         (flc >= 2) & is_sw, (flc == 2) & (~is_sw), (flc >= 3) & (~is_sw), (flc == 0) & (myz == 0) & (~has_mh)],
        [8.0, 0.0, 0.0, 5.0, -15.0, -22.0, -5.0], default=0.0,
    )
    recs = [{"date": d, "rate_ho_zt": float(g[g["d2_o_pct"] >= 0.055]["d2_is_zt"].mean()) if (g["d2_o_pct"] >= 0.055).any() else np.nan}
            for d, grp in hf.groupby("d2_dt") for g in [grp[grp["is_buyable_open"] & (~grp["nuclear_halt"]) & (~grp["promo_freeze"])]]]
    dfs = pd.DataFrame(recs).sort_values("date")
    dfs["r20"] = dfs["rate_ho_zt"].shift(1).rolling(20, min_periods=5).mean().fillna(0.45)
    r20v = hf["d2_dt"].map(dfs.set_index("date")["r20"].to_dict()).fillna(0.45).to_numpy()
    q_pen = -np.where((~wk_mask) & (hf["d2_o_pct"].to_numpy() < np.where(r20v < 0.45, 0.035, 0.031)), np.where(r20v < 0.45, 25.0, 15.0), 0.0)
    d_ov = np.where((~clean_brk60) & (dd20 <= 0.82), -10.0, 0.0)
    bon_tp = np.where((open_cnt == 1) & (seal_time <= "10:30:00") & (hf["d1_seal_tightness"] >= 38.0), 5.0, 0.0) + np.where(hf["has_ir_pit"], 5.0, 0.0)

    dt1 = pg_m[pg_m["rk_theme"] == 1].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
    dt2 = pg_m[pg_m["rk_theme"] == 2].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
    dt3 = pg_m[pg_m["rk_theme"] == 3].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
    _t1m = hf["d2_dt"].map(dt1["p_theme_med"].to_dict()).fillna(0.0).to_numpy()
    _t3m = hf["d2_dt"].map(dt3["p_theme_med"].to_dict()).fillna(0.0).to_numpy()
    sc_t3_pen = np.where((_t1m >= 65.0) & (_t1m - _t3m >= 35.0) & (_t3m < 42.0) & (hf["rk_theme"].to_numpy() >= 3), -15.0, 0.0)
    v18_pen = (
        np.where(hf["mkt_zt_cnt"] >= 100, -15.0, np.where(hf["mkt_zt_cnt"] >= 95, -10.0, 0.0))
        + np.where(hf["mkt_seal_rate"] >= 0.80, -10.0, 0.0)
        + np.where((hf["plate_d2_yizi_cnt"] >= 1) & (hf["mcap"] > 90.0), -25.0, 0.0) + sc_t3_pen
    )
    sp_v = hf["s_prior_wk"].to_numpy() + name_sub20 + y_v17 * 0.5
    sq_v = hf["s_quant_dual"].to_numpy() + q_pen + d_ov + bon_tp + rk_fix + y_v17 * 0.5
    v20_pen = np.where(hf["d2_dt"].isin(fb20_dates).to_numpy(), -25.0, 0.0)
    sc_v = sp_v + sq_v + v18_pen + v20_pen
    hf["sp_v"], hf["sc_t3_pen"], hf["thr_vec"], hf["v20_pen"], hf["score_active"] = sp_v, sc_t3_pen, thr_vec, v20_pen, sc_v
    hf["pass_l1"], hf["pass_l2"], hf["pass_l3"], hf["pass_nd"], hf["pass_ac"] = pass_l1, pass_l2, pass_l3, pass_nd, pass_ac
    hf["common_ok"], hf["open_in_win"] = common_ok, ((wk_mask & hf["d2_o_pct"].between(0.020, 0.088).to_numpy()) | ((~wk_mask) & hf["d2_o_pct"].between(0.022, 0.078).to_numpy()))
    p_tight = (hf["d1_seal_tightness"] >= 37.0).to_numpy()
    m_t1 = hf["common_ok"].to_numpy() & hf["open_in_win"].to_numpy() & (sp_v >= 45.0) & (sc_v >= thr_vec)
    m_t2 = (common_ok & (hf["p_sz"] == 1).to_numpy() & (hf["is_pioneer_word"] | hf["notice_hard"] | hf["is_ma"] | hf["has_new_term"] | hf["own_new_term"]).to_numpy()
            & hf["d2_o_pct"].between(0.035, 0.078).to_numpy() & (hf["buyable_mkt_open_rk"] <= 3).to_numpy()
            & (hf["d1_seal_tightness"] >= 15.0).to_numpy() & ((hf["f_dd20_d0"] <= 0.88) | (hf["clean_brk60"] == 1)).to_numpy())
    mm = ((m_t1 & pass_l1 & pass_l2 & pass_l3 & pass_nd & pass_ac) | (m_t2 & pass_l2)) & p_tight
    mmon = hf["common_ok"].to_numpy() & wk_mask & hf["d2_o_pct"].between(0.015, 0.090).to_numpy() & (sp_v >= 38.0) & (sc_v >= thr_vec) & pass_l1 & pass_l2 & pass_l3 & pass_nd & pass_ac & p_tight
    tot_v18 = mm | (mmon & (~mm))
    cat_ok = (hf["notice_hard"] | hf["is_ma"] | hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"]).to_numpy()
    fb_dom = (hf["common_ok"].to_numpy() & hf["open_in_win"].to_numpy() & pass_l1 & pass_l2 & pass_l3 & pass_nd & pass_ac & p_tight
              & np.isin(hf["rk_theme"].fillna(99).to_numpy(), [2, 3]) & (tbrk == 1) & (hf["xq_pre_d2"].to_numpy() < 4)
              & (hf["f_pos20_d0"].fillna(0.5).to_numpy() <= 0.40) & cat_ok & (hf["lhb_lh_cnt_d1"].to_numpy() == 0)
              & (hf["surf_yz_d1"].to_numpy() != 1) & ((sc_v - sc_t3_pen) >= 295.0))
    tot_v19 = tot_v18 | fb_dom
    sv = np.where(mm, sc_v + 1000.0, np.where(mmon, sc_v, sc_v + 500.0))

    dom_nd, melee = set(), set()
    for d in sorted(dt1.index):
        r1 = dt1.loc[d]; r2 = dt2.loc[d] if d in dt2.index else None; r3 = dt3.loc[d] if d in dt3.index else None
        m1, m2 = float(r1["p_theme_med"]), float(r2["p_theme_med"]) if r2 is not None else 0.0
        s1, s2 = int(r1["p_sz_max"]), int(r2["p_sz_max"]) if r2 is not None else 1
        if ((m1 - m2) >= 20.0) or ((s1 >= 6) and (s1 / max(1, s2) >= 2.0)):
            sub_d = hf[(hf["d2_dt"] == d) & tot_v18]
            if not (len(sub_d) > 0 and (sub_d["plate"] == r1["plate"]).any()):
                dom_nd.add(d)
        if r1 is not None and r2 is not None and r3 is not None:
            if (m1 - float(r3["p_theme_med"])) <= 15.0 and max(s1, s2, int(r3["p_sz_max"])) <= 5 and min(s1, s2, int(r3["p_sz_max"])) >= 2:
                melee.add(d)
    sub_t = hf[tot_v19].copy(); sub_t["_sv"] = sv[tot_v19]
    bad_dts = {d for d, grp in sub_t.groupby("d2_dt") if (grp["rk_theme"] == 1).any() and pd.notna(grp.sort_values("_sv", ascending=False).iloc[0]["rk_theme"]) and grp.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] >= 4}
    dom_blk = np.array([(d in dom_nd and rk == 3) for d, rk in zip(hf["d2_dt"], hf["rk_theme"])], dtype=bool)
    mel_blk = np.array([(d in melee) and (not ((mrk <= 2) or bool(nh) or bool(hm))) for d, mrk, nh, hm in zip(hf["d2_dt"], hf["buyable_mkt_open_rk"], hf["notice_hard"], hf["is_ma"])], dtype=bool)
    hf["sv_v20"], hf["pass_v20"] = sv, (tot_v19 & (~hf["d2_dt"].isin(bad_dts)).to_numpy() & (~dom_blk) & (~mel_blk))
    return hf


def _build_mtm_030(c6: str, b_dt: str, e_dt: str, b_px: float, r30: float, adj_map: dict, cal: list[str], d2i: dict[str, int]) -> list[list[Any]]:
    bi, ei = d2i.get(b_dt), d2i.get(e_dt)
    if bi is None or ei is None:
        return []
    bb = adj_map.get((c6, b_dt))
    b_adj = (b_px * bb[1]) if (bb is not None and bb[1] > 0) else 1.0
    prev_v = b_adj
    pairs = []
    for ti in range(bi, ei):
        ab = adj_map.get((c6, cal[ti]))
        cur_c = ab[0] if (ab is not None and ab[0] > 0) else prev_v
        pairs.append([cal[ti], float(cur_c / prev_v)])
        prev_v = cur_c
    if ei > bi:
        pairs.append([cal[ei], float((b_adj * (1.0 + r30)) / prev_v)])
    return pairs


def _load_extra_5m_into(bars: dict, needed: set[tuple[str, str]], max_dt: str) -> dict[str, int]:
    from step0_prepare_rebuild_data import LOCAL_5M_FILES
    miss = {k for k in needed if k not in bars and k[1] <= max_dt}
    added = {"parquet": 0}
    if not miss:
        return added
    mc6, mdt = {c for c, _ in miss}, {d for _, d in miss}
    for fp in list(LOCAL_5M_FILES) + [SIM / "backtests_astock2/data_5y/cand_3to4_5m_bars.parquet"]:
        if not fp.exists() or not miss:
            continue
        import pyarrow.dataset as pds
        pcols = set(pds.dataset(fp).schema.names)
        cc = "c6" if "c6" in pcols else ("code" if "code" in pcols else None)
        dc = "date" if "date" in pcols else ("dt" if "dt" in pcols else None)
        hc = "hhmm_int" if "hhmm_int" in pcols else ("hhmm" if "hhmm" in pcols else None)
        if not (cc and dc and hc):
            continue
        req = [cc, dc, hc, "open", "high", "low", "close"] + [x for x in ("volume", "amount") if x in pcols]
        dfp = pd.read_parquet(fp, columns=req)
        dfp["_c6"] = dfp[cc].astype(str).str[:6].str.zfill(6)
        dfp["_dt"] = dfp[dc].astype(str).str[:10]
        dfp = dfp[dfp["_c6"].isin(mc6) & dfp["_dt"].isin(mdt)].copy()
        if dfp.empty:
            continue
        dfp["_hh"] = dfp[hc].astype(str).str.replace(":", "").str[:4].astype(int) if dfp[hc].dtype == object else dfp[hc].astype(int)
        for col in ("volume", "amount"):
            if col not in dfp.columns:
                dfp[col] = 0.0
        for (c6, dt), grp in dfp.sort_values(["_c6", "_dt", "_hh"]).groupby(["_c6", "_dt"], sort=False):
            if (c6, dt) in miss and len(grp) >= 12:
                bars[(c6, dt)] = grp[["_hh", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                miss.discard((c6, dt))
                added["parquet"] += 1
    return added


def eval_1to2_hist(
    inv: dict[str, Any],
    tr12: dict[str, Any],
    cal_5y: list[str],
    s42_p12: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score ALL non-yizi first boards <= 2026-11-11 and simulate every V19+V20 passing candidate."""
    hf = _build_hist_fb_table(inv, tr12)
    hf = _attach_invariant_hist(hf, inv)
    hf = _score_hist_v20(hf, tr12, inv["fb20_dates"])
    m5y = (hf["d2_dt"] >= "2021-11-15") & (hf["d2_dt"] <= inv["end_dt"])
    pass_df = hf[m5y & hf["pass_v20"]].copy().reset_index(drop=True)

    # Backfill missing 5m bars ONLY for newly-passing pairs absent from s42 baseline pool
    s42_map = {}
    if s42_p12 is not None and not s42_p12.empty:
        for r in s42_p12.itertuples(index=False):
            s42_map[(str(r.dt), str(r.c6).zfill(6))] = r

    ctx_sim = {
        "all_dts": inv["all_dts"], "dt_to_idx": inv["dt_to_idx"], "price_lookup": inv["price_lookup"],
        "amt_lookup": inv["amt_lookup"], "tape_map": inv["tape_map"], "xq_by_c6": inv["xq_by_c6"],
        "bars_5m_map": dict(inv["bars_5m_map"]),
    }
    need_pairs = set()
    for r in pass_df.itertuples(index=False):
        if (str(r.d2_dt), str(r.c6).zfill(6)) not in s42_map:
            idx2 = inv["dt_to_idx"].get(str(r.d2_dt), -1)
            if idx2 >= 0:
                for off in range(0, 6):
                    if idx2 + off < len(inv["all_dts"]):
                        need_pairs.add((str(r.c6).zfill(6), inv["all_dts"][idx2 + off]))
    _load_extra_5m_into(ctx_sim["bars_5m_map"], need_pairs, inv["end_dt"])

    sim_fn = u12.make_trade_sim(ctx_sim, use_m1_d3_exempt=True)
    by_c, dmap, adj_map = inv["by_c"], inv["dmap"], inv["adj_close_map"]
    d2i = {d: i for i, d in enumerate(cal_5y)}
    rows = []
    for row in pass_df.itertuples(index=False):
        rdict = row._asdict()
        d2, c6 = str(row.d2_dt), str(row.c6).zfill(6)
        sv_off = float(row.sv_v20) - float(row.score_active)
        tr = sim_fn(rdict)
        if tr is None:
            continue
        e_dt, e_hhmm, b_px, e_px, e_open = str(tr["exit_date"]), int(tr["exit_hhmm"]), float(tr["buy_price"]), float(tr["exit_price"]), bool(tr["exit_at_open"])
        eb = dmap.get((c6, e_dt))
        if eb is not None and e_hhmm >= 1455 and bool(eb.is_dt_exact):
            gc = by_c[c6]
            hits = gc.index[gc["dt_str"] == e_dt]
            if len(hits) > 0:
                k = int(hits[0]) + 1
                while k < len(gc) - 1 and bool(gc.loc[k, "is_yz_dt_exact"]):
                    k += 1
                nb = gc.loc[k]
                e_dt, e_hhmm, e_px, e_open = str(nb.dt_str), 925, round(float(nb.open), 2), True
        bb, eb2 = dmap.get((c6, d2)), dmap.get((c6, e_dt))
        adj_r = (float(eb2.adjf) / float(bb.adjf)) if (bb is not None and eb2 is not None and bb.adjf > 0) else 1.0
        r20 = round((e_px / b_px) * adj_r * (1.0 - 0.0020) - 1.0, 4)
        r30 = (1.0 + r20) / 0.9980 * 0.9970 - 1.0
        r80 = (1.0 + r20) / 0.9980 * 0.9920 - 1.0
        pairs30 = _build_mtm_030(c6, d2, e_dt, b_px, r30, adj_map, cal_5y, d2i)
        rows.append({
            "dt": d2, "exit_dt": e_dt, "buy_hhmm": int(tr["buy_hhmm"]), "exit_hhmm": e_hhmm,
            "c6": c6, "name": str(row.name), "plate": str(row.plate), "score": float(row.score_active),
            "_sc_use": float(row.score_active), "thr_eff": float(row.thr_vec),
            "net_ret_030": float(r30), "net_ret_080": float(r80), "mtm_pairs_030": pairs30,
            "sort_key_extra": (sv_off, 0.0), "open_pct": float(row.d2_o_pct),
            "exit_at_open": e_open, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    return pd.DataFrame(rows), pass_df


def _load_tf_notice_flags(codes: set[str], end_dt: str = "2026-12-03") -> dict[str, list[tuple[str, str, bool, bool]]]:
    out = defaultdict(list)
    if not codes:
        return out
    con = sqlite3.connect(f"file:{u12.DB_NOTICES_PATH}?mode=ro", uri=True)
    for sc, pdt, adt, ts in con.execute(
        "SELECT sec_code, pub_datetime_cst, trade_date_avail, title FROM notices WHERE pub_datetime_cst >= '2026-11-01' AND pub_datetime_cst <= ?",
        (f"{end_dt} 09:25:00",),
    ):
        c6 = str(sc)[:6].zfill(6)
        if c6 in codes and pdt:
            t_s = str(ts or "")
            is_neg = bool(u12.NEG_NOTICE_PAT.search(t_s)) or bool(u12.BAD_NOTICE_PAT.search(t_s))
            n_ma = False if is_neg else bool(u12.MA_NOTICE_PAT.search(t_s))
            n_earn = bool(u12.EARN_NOTICE_PAT.search(t_s))
            if n_ma or n_earn:
                out[c6].append((str(pdt), str(adt or ""), n_ma, n_earn))
    con.close()
    for c6 in out:
        out[c6].sort(key=lambda x: x[0])
    return out


def _retag_1to2_tf_cache(c1: dict[str, Any], tr12: dict[str, Any], ntf_map: dict[str, list]) -> dict[str, Any]:
    out = json.loads(json.dumps(c1))
    d1, d2 = str(out["d1_date"])[:10], str(out["next_dt"])[:10]
    st5, pwh = tr12["stock_theme_5y"], tr12["pioneer_word_history"]
    cut_lo = (datetime.date.fromisoformat(d1) - datetime.timedelta(days=4)).isoformat()
    cut_hi = f"{d2} 09:25:00"
    new_cands = []
    for c in out.get("candidates", []):
        c6 = str(c["c6"]).zfill(6)
        ti = st5.get((d1, c6)) or _default_ti()
        n_ma_db = n_earn_db = False
        for pdt, adt, fm, fe in ntf_map.get(c6, []):
            if cut_lo <= pdt < cut_hi and (not adt or adt <= d2):
                n_ma_db |= fm; n_earn_db |= fe
        is_ma_f = bool(ti["is_ma"] or (False if c.get("notice_bad", False) else n_ma_db))
        is_earn_f = bool(ti["is_earn"] or n_earn_db)
        is_st = bool(c.get("is_st", False)) or ("ST" in ti["name"].upper()) or ("退" in ti["name"])
        rk_c, p_sz = int(ti["rk_c"]), int(ti["p_sz"])
        nh_c = bool(c.get("notice_hard", False)) and (not bool(c.get("notice_bad", False)))
        sp_d = round(
            (28 if rk_c == 1 else (16 if rk_c == 2 else (8 if rk_c == 3 else 0)))
            + (18 if p_sz >= 4 else (10 if p_sz >= 2 else -15))
            + (12 if ti["has_new"] else 0) + (8 if ti["own_new"] else 0) + (10 if ti["spark"] > 0 else 0)
            + (18 if nh_c else 0) + (18 if is_ma_f else 0) + (12 if ti["is_tech_c"] else 0)
            + (12 if ti["gap_c"] >= 20.0 else 0)
            + float(np.clip((ti["t_score_c"] - 100.0) * 0.25, 0.0, 25.0))
            + float(np.clip((ti["s_elo"] - 100.0) * 0.35, -10.0, 18.0)),
            2,
        )
        is_pio = False
        for m in PIONEER_RE.finditer(f"{ti.get('r_short', '')} {c.get('name', '')}"):
            w = norm_term(m.group(0))
            if w in pwh and (1 <= sum(1 for ds in pwh[w] if ds <= d1) <= 3):
                is_pio = True
                break
        is_ht = bool(HARD_TECH_12_RE.search(str(ti["plate"])))
        cs3 = str(c.get("csrc_ind", ""))[:3] if c.get("csrc_ind") else "UNK"
        is_out = bool(is_ht and (cs3 in u12.CSRC_PURE_OUTSIDER) and not (nh_c or is_ma_f))
        pass_l1, pass_l2, pass_ac = not bool(ti["is_event_basket"]), not bool(ti["is_dying_pulse"]), (p_sz <= 35) and (not bool(c.get("notice_bad", False)))
        gate_ok = bool((not is_st) and (not is_earn_f) and (not bool(c.get("notice_bad", False)))
                       and (18.0 <= float(c["mcap"]) <= 220.0) and (float(c["to"]) <= 20.0)
                       and (not (int(c.get("zt_cnt_pre20", 0)) >= 4 and float(c.get("pos20_d0", 0.5)) > 0.38))
                       and (float(c["pre_c"]) <= 60.0))
        c.update({
            "plate": ti["plate"], "r_short": ti["r_short"], "elo_rk": rk_c, "theme_score": round(float(ti["t_score_c"]), 2),
            "elo": round(float(ti["p_elo"]), 2), "s_elo": round(float(ti["s_elo"]), 2), "p_sz": p_sz,
            "sub_cluster_cnt": int(ti["sub_cluster_cnt"]), "has_new_term": bool(ti["has_new"]), "own_new": bool(ti["own_new"]),
            "is_pioneer_word": is_pio, "spark_bonus": float(ti["spark"]), "has_2b_lead": bool(ti["has_2b_lead"]),
            "is_event_basket": bool(ti["is_event_basket"]), "is_broad_ind": bool(ti["is_broad_ind"]),
            "is_dying_pulse": bool(ti["is_dying_pulse"]), "pass_l1": pass_l1, "pass_l2": pass_l2, "pass_ac": pass_ac,
            "is_ma": is_ma_f, "is_tech": bool(ti["is_tech_c"]), "is_earn": is_earn_f, "is_st": is_st, "gate_ok": gate_ok,
            "purifier_ok": bool(pass_l1 and pass_l2 and pass_ac and bool(c.get("p_tight", False)) and gate_ok),
            "is_pure_outsider": is_out, "name_pen": -20.0 if is_out else 0.0, "s_prior_dual": sp_d,
        })
        new_cands.append(c)
    df_c = pd.DataFrame(new_cands)
    if not df_c.empty:
        vp = df_c[(df_c["plate"] != "其他") & (~df_c["is_event_basket"])]
        pg = vp.groupby("plate", as_index=False).agg(p_sz_max=("p_sz", "max"), p_theme_med=("s_prior_dual", "median"))
        pg_m = pg[pg["p_sz_max"] >= 2].copy()
        pg_m["rk_theme"] = pg_m["p_theme_med"].rank(ascending=False, method="min").astype(int)
        pg_m = pg_m.sort_values(["rk_theme", "p_theme_med"], ascending=[True, False]).reset_index(drop=True)
        rk_map = dict(zip(pg_m["plate"], pg_m["rk_theme"]))
        med_map = dict(zip(pg_m["plate"], pg_m["p_theme_med"]))
        for c in new_cands:
            c["rk_theme"] = int(rk_map.get(c["plate"], 99))
            c["p_theme_med"] = float(med_map.get(c["plate"], 0.0))
        t1 = pg_m[pg_m["rk_theme"] == 1].iloc[0] if (pg_m["rk_theme"] == 1).any() else None
        t2 = pg_m[pg_m["rk_theme"] == 2].iloc[0] if (pg_m["rk_theme"] == 2).any() else None
        t3 = pg_m[pg_m["rk_theme"] == 3].iloc[0] if (pg_m["rk_theme"] == 3).any() else None
        m1 = float(t1["p_theme_med"]) if t1 is not None else 0.0
        m2 = float(t2["p_theme_med"]) if t2 is not None else 0.0
        m3 = float(t3["p_theme_med"]) if t3 is not None else 0.0
        s1 = int(t1["p_sz_max"]) if t1 is not None else 0
        s2 = int(t2["p_sz_max"]) if t2 is not None else 1
        s3 = int(t3["p_sz_max"]) if t3 is not None else 0
        out["theme_structure"] = {
            "is_dominant_t1": bool(t1 is not None and (((m1 - m2) >= 20.0) or ((s1 >= 6) and (s1 / max(1, s2) >= 2.0)))),
            "dom_t1_plate": str(t1["plate"]) if t1 is not None else "",
            "is_melee": bool(t1 is not None and t2 is not None and t3 is not None and (m1 - m3) <= 15.0 and max(s1, s2, s3) <= 5 and min(s1, s2, s3) >= 2),
            "t1_med": round(m1, 2), "t2_med": round(m2, 2), "t3_med": round(m3, 2),
            "v18_dom_t3": bool(m1 >= 65.0 and (m1 - m3) >= 35.0 and m3 < 42.0), "t1_sz": s1, "t2_sz": s2, "t3_sz": s3,
        }
    out["candidates"] = new_cands
    return out


def eval_1to2_tf(tr12: dict[str, Any], s42_bundle: dict[str, Any], p_trib: dict[str, Any], tf_030: dict, tf_080: dict) -> pd.DataFrame:
    """Re-score ALL 16 TF days (913 raw cands) under tr12 and simulate all passing trades cleanly."""
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    all_tf_codes = {
        str(c["c6"]).zfill(6)
        for d in sig
        for c in json.loads((tmp / f"day_{d['sig_date']}" / "1to2_premarket_cache.json").read_text(encoding="utf-8")).get("candidates", [])
    }
    ntf_map = _load_tf_notice_flags(all_tf_codes, "2026-12-03")
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("1to2", [])}

    rows_12, need_sim = [], set()
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c1_raw = json.loads((tmp / f"day_{sdt}" / "1to2_premarket_cache.json").read_text(encoding="utf-8"))
        c1 = _retag_1to2_tf_cache(c1_raw, tr12, ntf_map)
        thr1 = float(c1.get("mkt_sentiment", {}).get("tot_thr", 304.8))
        df1, _ = f12.evaluate_1to2_v19_df(c1, q, mock_map={})
        if df1.empty:
            continue
        for r in df1[df1["passed_base"].astype(bool) & (df1["tot_v18"] >= thr1)].to_dict("records"):
            c6 = str(r["c6"]).zfill(6)
            if (bdt, c6) not in tf30_12:
                need_sim.add(c6)
            rows_12.append({
                "dt": bdt, "c6": c6, "name": str(r.get("name", c6)), "plate": str(r.get("plate", "")),
                "score": float(r["tot_v18"]), "thr_eff": thr1, "sv_off": float(r["rank_sv"]) - float(r["tot_v18"]),
                "open_pct": float(r["o_pct"]), "trig_p": float(r["trig_p"]),
                "is_direct": bool(r["is_direct_open"]), "xq_pre": float(r.get("xq_cnt_pre", 0.0) or 0.0),
            })

    if not rows_12:
        return pd.DataFrame()
    cache_sim = spl._build_tf_sim_context(p_trib, need_sim)
    cal_set = set(p_trib["tf_data_full"]["cal_w"])
    dc_map = cache_sim["daily_by_code"]
    out = []
    for r in rows_12:
        key = (r["dt"], r["c6"])
        if key in tf30_12:
            t3 = tf30_12[key]
            if bool(t3.get("is_untrig", False)):
                continue
            pairs30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80_12.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
            out.append({
                "dt": r["dt"], "exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]),
                "exit_hhmm": int(t3["exit_hhmm"]), "c6": r["c6"], "name": r["name"], "plate": r["plate"],
                "score": r["score"], "_sc_use": r["score"], "thr_eff": r["thr_eff"],
                "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": pairs30,
                "sort_key_extra": (r["sv_off"], 0.0), "open_pct": r["open_pct"],
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
        else:
            dc = dc_map.get(r["c6"])
            if dc is None or r["dt"] not in dc["d2i"]:
                continue
            b0 = dc["d2i"][r["dt"]]
            bh, bpx, untr = 925, float(dc["open_raw"][b0]), False
            if not r["is_direct"]:
                arr_b = cache_sim["b1m"].get(key) if key in cache_sim["b1m"] else cache_sim["b5m"].get(key)
                filled = False
                if arr_b is not None:
                    for rb in arr_b:
                        if int(rb[0]) > 1130:
                            break
                        if float(rb[2]) >= r["trig_p"] - 1e-4:
                            bh, bpx, filled = int(rb[0]), min(float(dc["zt_px"][b0]), max(float(rb[1]), r["trig_p"])), True
                            break
                if not filled:
                    untr = True
            if untr:
                continue
            s30, s80 = spl._sim_tf_one("1to2", r["dt"], r["c6"], r["name"], r["score"], r["open_pct"] * 100.0, bh, bpx, r["xq_pre"], cache_sim, cal_set)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            out.append({
                "dt": r["dt"], "exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]),
                "exit_hhmm": int(s30["exit_hhmm"]), "c6": r["c6"], "name": r["name"], "plate": r["plate"],
                "score": r["score"], "_sc_use": r["score"], "thr_eff": r["thr_eff"],
                "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30,
                "sort_key_extra": (r["sv_off"], 0.0), "open_pct": r["open_pct"],
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
    return pd.DataFrame(out)
