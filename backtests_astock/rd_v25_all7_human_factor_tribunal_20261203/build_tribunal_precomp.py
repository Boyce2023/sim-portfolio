#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_tribunal_precomp.py — Read-only PIT Feature & Simulator Precomputation Cache
for All-7-Strategy Human Capital-Flow Factor Forensic Tribunal.

Builds `_cache/tribunal_precomp.pkl` containing strictly zero-lookahead (`full` and `trunc2024`)
factor-decomposed matrices, causal V25 trade outcomes (30bps & 80bps), True-Future candidates,
and Raw Board Pools (`2021-11-16..2026-12-03`) for all 7 post-surgery V25.0 strategies:
  1to2, 2to3, 3to4 (NoML), 4to5, high, 20cm, fangong.

Zero yfinance (D12). Read-only SQLite (?mode=ro). Zero edits outside rd_v25_all7_human_factor_tribunal_20261203/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import bisect
import datetime
import json
import pickle
import re
import sqlite3
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import baostock as bs
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

REBUILD_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
V25_MIRROR_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
V231_DIR = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
CLEAN3_DIR = SIM / "backtests_astock/clean_3strategies_mutual_upgrade_20261117"
AUDIT_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"
SCRIPTS_DIR = SIM / "scripts"

for _p in (REBUILD_DIR, DEEP_DIR, V25_MIRROR_DIR, V231_DIR, CLEAN3_DIR, AUDIT_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
from stage0_parity_and_audit import V232_STRAT_CFGS  # noqa: E402
import upgrade_1to2_pit as u12  # noqa: E402
import fast_4to5_today as f45  # noqa: E402
import step0_prepare_rebuild_data as s0  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
import part2_true_future_pnl as p2pnl  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def extract_1to2_terms_for_cutoff(end_cutoff: str, df12_ref: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly PIT extraction of ALL 44 human scoring terms & gate masks from `upgrade_1to2_pit`
    at cutoff (`2026-11-16` or `2024-12-31`), matched cleanly to `pools_ext['1to2']`.
    """
    t0 = time.time()
    print(f"  [1to2 Extract cutoff={end_cutoff}] running strictly truncated PIT build...", flush=True)
    df_daily, all_dts, zt_cnt_map, dt_cnt_map, seal_rate_map, promo_ma5_map = u12.load_full_prices_pit(end_cutoff)
    stock_theme_5y, pioneer_word_history = u12.build_8y_purified_theme_metadata_pit(df_daily, end_cutoff)

    fb = df_daily[df_daily["is_first_board"] & (~df_daily["is_yizi"]) & (df_daily["dt_str"] >= "2021-01-04")].copy()
    c6_set = set(fb["c6"].unique())

    notice_by_c6 = defaultdict(list)
    if os.path.exists(u12.DB_NOTICES_PATH):
        conn_notices = sqlite3.connect(f"file:{u12.DB_NOTICES_PATH}?mode=ro", uri=True)
        for sec_code, pub_dt, avail_dt, title in conn_notices.execute(
            "SELECT sec_code, pub_datetime_cst, trade_date_avail, title FROM notices WHERE pub_datetime_cst >= '2020-12-25' AND pub_datetime_cst <= ?",
            (f"{end_cutoff} 09:25:00",),
        ):
            c6 = str(sec_code)[:6].zfill(6)
            if c6 not in c6_set or not pub_dt:
                continue
            ts = str(title or "")
            is_neg = bool(u12.NEG_NOTICE_PAT.search(ts)) or bool(u12.BAD_NOTICE_PAT.search(ts))
            if is_neg:
                flags = (False, False, False, bool(u12.EARN_NOTICE_PAT.search(ts)), True)
            else:
                flags = (
                    bool(u12.HARD_NOTICE_ORIG_PAT.search(ts)),
                    bool(u12.HARD_NOTICE_PAT.search(ts)),
                    bool(u12.MA_NOTICE_PAT.search(ts)),
                    bool(u12.EARN_NOTICE_PAT.search(ts)),
                    False,
                )
            if any(flags):
                notice_by_c6[c6].append((str(pub_dt), str(avail_dt or ""), flags))
        conn_notices.close()

    if os.path.exists(u12.PARQUET_TOX_PATH):
        df_tox = pd.read_parquet(u12.PARQUET_TOX_PATH)
        df_tox = df_tox[df_tox["pub_datetime_cst"].astype(str) <= f"{end_cutoff} 09:25:00"]
        for sec_code, pub_dt, title in df_tox[["sec_code", "pub_datetime_cst", "title"]].itertuples(index=False):
            c6 = str(sec_code)[:6].zfill(6)
            if c6 not in c6_set or not pub_dt:
                continue
            ts = str(title or "")
            is_neg = bool(u12.NEG_NOTICE_PAT.search(ts)) or bool(u12.BAD_NOTICE_PAT.search(ts)) or ("澄清" in ts)
            if is_neg:
                notice_by_c6[c6].append((str(pub_dt), "", (False, False, False, bool(u12.EARN_NOTICE_PAT.search(ts)), True)))

    for c6 in notice_by_c6:
        notice_by_c6[c6].sort(key=lambda x: x[0])

    rows_meta = []
    cols_needed = [
        "c6", "dt_str", "d2_dt", "mcap", "amount", "f_dd20_d0", "f_dd60_d0", "f_pos20_d0",
        "f_d0_pct", "f_ret_pre10", "to", "f_d1_vol_ratio", "f_zt_cnt_pre20", "f_break60", "close", "d1_seal_tightness",
    ]
    for r in fb[cols_needed].itertuples(index=False):
        c6, d1 = r.c6, r.dt_str
        d2 = r.d2_dt if (pd.notna(r.d2_dt) and r.d2_dt <= end_cutoff) else end_cutoff
        ti = stock_theme_5y.get((d1, c6))
        if ti is None:
            ti = {
                "name": "", "plate": "其他", "r_short": "其他",
                "rk_c": 99, "t_score_c": 95.0, "gap_c": 0.0,
                "p_elo": 100.0, "s_elo": 100.0, "p_sz": 1, "n_yizi": 0,
                "has_new": False, "own_new": False, "spark": 0.0, "has_2b_lead": False,
                "is_ma": False, "is_tech_c": False, "is_earn": False,
                "is_event_basket": False, "is_broad_ind": False,
                "sub_cluster_cnt": 1, "is_dying_pulse": False,
            }

        start_cut = (datetime.date.fromisoformat(d1) - datetime.timedelta(days=4)).isoformat()
        end_cut = f"{d2} 09:25:00"
        nh_o = nh_c = n_ma = n_earn = n_bad = False
        nlist = notice_by_c6.get(c6)
        if nlist:
            lo = bisect.bisect_left(nlist, (start_cut, "", ()))
            for idx_n in range(lo, len(nlist)):
                pdt, adt, fl = nlist[idx_n]
                if pdt >= end_cut:
                    break
                if adt and adt > d2:
                    continue
                nh_o |= fl[0]; nh_c |= fl[1]; n_ma |= fl[2]; n_earn |= fl[3]; n_bad |= fl[4]
        if n_bad:
            nh_c = False; nh_o = False; n_ma = False

        is_st = "ST" in ti["name"].upper() or "退" in ti["name"]
        is_ma_f = bool(ti["is_ma"] or n_ma)
        is_earn_f = bool(ti["is_earn"] or n_earn)
        rk_c, p_sz = ti["rk_c"], ti["p_sz"]

        t_rk_c = 28.0 if rk_c == 1 else (16.0 if rk_c == 2 else (8.0 if rk_c == 3 else 0.0))
        t_psz = 18.0 if p_sz >= 4 else (10.0 if p_sz >= 2 else -15.0)
        t_has_new = 12.0 if ti["has_new"] else 0.0
        t_own_new = 8.0 if ti["own_new"] else 0.0
        t_spark = 10.0 if ti["spark"] > 0 else 0.0
        t_nh_c = 18.0 if nh_c else 0.0
        t_is_ma = 18.0 if is_ma_f else 0.0
        t_is_tech = 12.0 if ti["is_tech_c"] else 0.0
        t_gap20 = 12.0 if ti["gap_c"] >= 20.0 else 0.0
        t_tscore = float(np.clip((ti["t_score_c"] - 100.0) * 0.25, 0.0, 25.0))
        t_selo_sc = float(np.clip((ti["s_elo"] - 100.0) * 0.35, -10.0, 18.0))
        s_prior_dual = (
            t_rk_c + t_psz + t_has_new + t_own_new + t_spark
            + t_nh_c + t_is_ma + t_is_tech + t_gap20 + t_tscore + t_selo_sc
        )

        mcap = float(r.mcap) if pd.notna(r.mcap) else 50.0
        amt = float(r.amount) if pd.notna(r.amount) else 2e8
        dd20 = float(r.f_dd20_d0) if pd.notna(r.f_dd20_d0) else 0.90
        dd60 = float(r.f_dd60_d0) if pd.notna(r.f_dd60_d0) else 0.85
        pos20 = float(r.f_pos20_d0) if pd.notna(r.f_pos20_d0) else 0.50
        d0_pct = float(r.f_d0_pct) if pd.notna(r.f_d0_pct) else 0.0
        ret10 = float(r.f_ret_pre10) if pd.notna(r.f_ret_pre10) else 0.0
        to = float(r.to) if pd.notna(r.to) else 8.0
        vr = float(r.f_d1_vol_ratio) if pd.notna(r.f_d1_vol_ratio) else 1.5
        zt20 = int(r.f_zt_cnt_pre20) if pd.notna(r.f_zt_cnt_pre20) else 0
        brk60 = int(r.f_break60)

        seal_r = seal_rate_map.get(d1, 0.55)
        dt_cnt = dt_cnt_map.get(d1, 5)
        zt_cnt = zt_cnt_map.get(d1, 50)
        promo5 = promo_ma5_map.get(d1, 0.20)

        sc_mcap = 28.0 if 60 <= mcap <= 155 else (10.0 if 40 <= mcap < 60 else (-20.0 if mcap < 35 else 0.0))
        sc_amt = 18.0 if 2.2e8 <= amt <= 15e8 else (-25.0 if amt < 1.8e8 else -10.0)
        sc_dd20 = 42.0 if dd20 <= 0.82 else (32.0 if dd20 <= 0.86 else (18.0 if dd20 <= 0.90 else (-40.0 if dd20 > 0.95 else 0.0)))
        sc_dd60 = 18.0 if dd60 <= 0.76 else (10.0 if dd60 <= 0.82 else (-15.0 if dd60 > 0.92 else 0.0))
        sc_nshape = 22.0 if (zt20 >= 1 and dd20 <= 0.86) else (-20.0 if (zt20 >= 1 and dd20 > 0.92) else 0.0)
        sc_pos20 = 25.0 if pos20 <= 0.30 else (12.0 if pos20 <= 0.45 else (-35.0 if pos20 > 0.75 else 0.0))
        sc_d0 = 25.0 if d0_pct <= -0.010 else (15.0 if d0_pct <= 0.005 else (-35.0 if d0_pct > 0.030 else 0.0))
        sc_ret10 = 15.0 if ret10 <= 0.05 else (-35.0 if ret10 > 0.18 else 0.0)
        sc_to = 15.0 if to <= 9.0 else (8.0 if to <= 15.0 else (-25.0 if to > 18.0 else 0.0))
        sc_vol = 15.0 if vr <= 1.75 else (-15.0 if vr > 2.3 else 0.0)
        sc_mkt_seal = 18.0 if seal_r < 0.64 else (-25.0 if seal_r >= 0.72 else 0.0)
        sc_mkt_dt = 12.0 if dt_cnt <= 6 else (-15.0 if dt_cnt >= 15 else 0.0)
        sc_mkt_zt = 12.0 if zt_cnt >= 45 else (-18.0 if zt_cnt < 35 else 0.0)

        clean_brk60 = (brk60 == 1) and (ret10 <= 0.08) and (zt20 == 0) and (to <= 14.0)
        s_q_base_orig = sc_mcap + sc_amt + sc_dd20 + sc_dd60 + sc_nshape + sc_pos20 + sc_d0 + sc_ret10 + sc_to + sc_vol + sc_mkt_seal + sc_mkt_dt + sc_mkt_zt
        s_q_base_dual = (sc_mcap + sc_amt + 24.0 + sc_d0 + sc_ret10 + sc_to + sc_vol + sc_mkt_seal + sc_mkt_dt + sc_mkt_zt) if clean_brk60 else s_q_base_orig
        # Exact non-overlapping accounting decomposition for shape block:
        eff_dd20 = 0.0 if clean_brk60 else sc_dd20
        eff_dd60 = 0.0 if clean_brk60 else sc_dd60
        eff_nshape = 0.0 if clean_brk60 else sc_nshape
        eff_pos20 = 0.0 if clean_brk60 else sc_pos20
        eff_brk60 = 24.0 if clean_brk60 else 0.0

        gate_ok = bool((not is_st) and (not is_earn_f) and (not n_bad) and (18.0 <= mcap <= 220.0) and (to <= 20.0) and (not (zt20 >= 4 and pos20 > 0.38)) and (r.close <= 60.0))

        r_txt = str(ti.get("r_short", "")) + " " + str(ti.get("name", ""))
        is_pioneer_word = False
        for m in re.finditer(r"[\u4e00-\u9fa5A-Za-z0-9]{2,8}(?:技术|材料|产品|装备|芯片|器件|电池|系统|模块|平台|光模块|算法|模型|协议)", r_txt):
            w = u12.norm_term(m.group(0))
            if w in pioneer_word_history:
                prior = [d_seen for d_seen in pioneer_word_history[w] if d_seen <= d1]
                if 1 <= len(prior) <= 3:
                    is_pioneer_word = True
                    break

        rows_meta.append({
            "name": ti["name"], "plate": ti["plate"], "r_short": ti["r_short"],
            "p_elo": ti["p_elo"], "s_elo": ti["s_elo"], "p_sz": ti["p_sz"],
            "has_new_term": ti["has_new"], "own_new_term": ti["own_new"],
            "spark_bonus": ti["spark"], "is_ma": is_ma_f, "notice_hard": nh_c,
            "notice_bad": n_bad, "clean_brk60": int(clean_brk60), "gate_ok": gate_ok,
            "s_prior_dual": round(s_prior_dual, 2), "s_q_base_dual": round(s_q_base_dual, 2),
            "mkt_zt_cnt": zt_cnt, "mkt_dt_cnt": dt_cnt, "mkt_seal_rate": seal_r, "mkt_promo_ma5": promo5,
            "is_pioneer_word": is_pioneer_word, "is_event_basket": ti["is_event_basket"],
            "sub_cluster_cnt": ti["sub_cluster_cnt"], "is_dying_pulse": ti["is_dying_pulse"],
            # Individual prior terms
            "t_rk_c": t_rk_c, "t_psz": t_psz, "t_has_new": t_has_new, "t_own_new": t_own_new,
            "t_spark": t_spark, "t_nh_c": t_nh_c, "t_is_ma": t_is_ma, "t_is_tech": t_is_tech,
            "t_gap20": t_gap20, "t_tscore": t_tscore, "t_selo_sc": t_selo_sc,
            # Individual q_base terms
            "t_sc_mcap": sc_mcap, "t_sc_amt": sc_amt, "t_eff_dd20": eff_dd20, "t_eff_dd60": eff_dd60,
            "t_eff_nshape": eff_nshape, "t_eff_pos20": eff_pos20, "t_eff_brk60": eff_brk60,
            "t_raw_dd20": sc_dd20, "t_raw_pos20": sc_pos20, "t_brk60_delta": (24.0 - (sc_dd20 + sc_dd60 + sc_nshape + sc_pos20)) if clean_brk60 else 0.0,
            "t_sc_d0": sc_d0, "t_sc_ret10": sc_ret10, "t_sc_to": sc_to, "t_sc_vol": sc_vol,
            "t_sc_mkt_seal": sc_mkt_seal, "t_sc_mkt_dt": sc_mkt_dt, "t_sc_mkt_zt": sc_mkt_zt,
        })

    meta_df = pd.DataFrame(rows_meta, index=fb.index)
    fb_all = pd.concat([fb, meta_df], axis=1)
    hist_fb = fb_all[fb_all["d2_dt"].notna() & (fb_all["d2_dt"] <= end_cutoff)].copy().reset_index(drop=True)
    hist_fb = u12.compute_purifier_auction_scores_pit(hist_fb)
    hist_fb["gap_days"] = (pd.to_datetime(hist_fb["d2_dt"]) - pd.to_datetime(hist_fb["dt_str"])).dt.days
    hist_fb["c6"] = hist_fb["ticker"].astype(str).str[:6]

    # CSRC PIT
    df_csrc_pit = pd.read_csv(u12.CSV_CSRC_PIT_PATH)
    df_csrc_pit["c6"] = df_csrc_pit["sec_code"].astype(str).str.zfill(6)
    csrc_pit_lookup = defaultdict(list)
    for r in df_csrc_pit[["c6", "start_date", "end_date", "industry"]].itertuples(index=False):
        if str(r.start_date) <= end_cutoff:
            csrc_pit_lookup[r.c6].append((str(r.start_date), str(r.end_date), str(r.industry) if pd.notna(r.industry) else ""))

    def _get_ind(c6_v, dt_v):
        ivs = [x for x in csrc_pit_lookup.get(c6_v, []) if x[0] <= dt_v]
        if not ivs:
            return ""
        for s_d, e_d, ind in ivs:
            if s_d <= dt_v <= e_d:
                return ind
        return ivs[-1][2]
    hist_fb["csrc_ind"] = [_get_ind(c6, d2) for c6, d2 in zip(hist_fb["c6"], hist_fb["d2_dt"])]

    # Tape PIT (?mode=ro)
    conn_tape = sqlite3.connect(f"file:{u12.DB_TAPE_PATH}?mode=ro", uri=True)
    tape_df = pd.read_sql_query("SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count FROM zt_micro_tape WHERE trade_date <= ?", conn_tape, params=(end_cutoff,))
    conn_tape.close()
    tape_df = tape_df.drop_duplicates(["trade_date", "sec_code"])
    hist_fb = hist_fb.merge(tape_df, left_on=["dt_str", "c6"], right_on=["trade_date", "sec_code"], how="left")

    # IR PIT (?mode=ro)
    conn_ir = sqlite3.connect(f"file:{u12.DB_IR_QA_PATH}?mode=ro", uri=True)
    ir_df = pd.read_sql_query("SELECT sec_code, pub_datetime_cst FROM ir_qa WHERE pub_datetime_cst IS NOT NULL AND pub_datetime_cst <= ?", conn_ir, params=(f"{end_cutoff} 09:25:00",))
    conn_ir.close()
    ir_df["c6"] = ir_df["sec_code"].astype(str).str.zfill(6)
    ir_grp = ir_df.groupby("c6")["pub_datetime_cst"].apply(lambda s: np.sort(s.unique())).to_dict()
    ir_7d = np.zeros(len(hist_fb), dtype=bool)
    for idx, (c6, d2) in enumerate(zip(hist_fb["c6"], hist_fb["d2_dt"])):
        arr = ir_grp.get(c6)
        if arr is not None:
            pos = np.searchsorted(arr, f"{d2} 09:25:00", side="left")
            if pos > 0 and 0 <= (pd.Timestamp(d2) - pd.Timestamp(arr[pos - 1][:10])).days <= 8:
                ir_7d[idx] = True
    hist_fb["has_ir_pit"] = ir_7d

    # Xueqiu PIT (?mode=ro)
    con_xq = sqlite3.connect(f"file:{u12.DB_XUEQIU_PATH}?mode=ro", uri=True)
    xq_df = pd.read_sql_query("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2021-01-01' AND created_time_str <= ?", con_xq, params=(f"{end_cutoff} 09:25:00",))
    con_xq.close()
    xq_df["c6"] = xq_df["symbol"].astype(str).str[:6].str.zfill(6)
    xq_by_c6 = {c6: np.sort(g["created_time_str"].astype(str).to_numpy()) for c6, g in xq_df.groupby("c6")}
    xq_d2 = np.zeros(len(hist_fb), dtype=int)
    for i, (c6, d1, d2) in enumerate(zip(hist_fb["c6"], hist_fb["dt_str"], hist_fb["d2_dt"])):
        arr = xq_by_c6.get(c6)
        if arr is not None:
            xq_d2[i] = int(np.searchsorted(arr, f"{d2} 09:25:00", side="left") - np.searchsorted(arr, f"{d1} 00:00:00", side="left"))
    hist_fb["xq_pre_d2"] = xq_d2

    # LHB PIT
    lb = pd.read_parquet(u12.LHB_BUY_PATH, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME"])
    lb["dt_str"] = lb["TRADE_DATE"].astype(str).str[:10]
    lb["c6"] = lb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lb = lb[(lb["dt_str"] >= "2021-01-01") & (lb["dt_str"] <= end_cutoff)].drop_duplicates(["dt_str", "c6", "OPERATEDEPT_NAME"])
    lhb_map = {}
    for (dt, c6), grp in lb.groupby(["dt_str", "c6"], sort=False):
        seats = grp["OPERATEDEPT_NAME"].astype(str).tolist()
        lhb_map[(dt, c6)] = (sum(1 for s in seats if "拉萨" in s), int(any(u12.SURF_YZ_PURE.search(s) for s in seats)))
    hist_fb["lhb_lh_cnt_d1"] = [lhb_map.get((d1, c6), (0, 0))[0] for d1, c6 in zip(hist_fb["dt_str"], hist_fb["c6"])]
    hist_fb["surf_yz_d1"] = [lhb_map.get((d1, c6), (0, 0))[1] for d1, c6 in zip(hist_fb["dt_str"], hist_fb["c6"])]

    # Dynamic theme ranking
    valid_plate = hist_fb[(hist_fb["plate"] != "其他") & (~hist_fb["is_event_basket"])].copy()
    pg = valid_plate.groupby(["d2_dt", "plate"], as_index=False).agg(p_sz_max=("p_sz", "max"), p_theme_med=("s_prior_dual", "median"))
    pg_m = pg[pg["p_sz_max"] >= 2].copy()
    pg_m["rk_theme"] = pg_m.groupby("d2_dt")["p_theme_med"].rank(ascending=False, method="min")
    hist_fb = hist_fb.merge(pg_m[["d2_dt", "plate", "rk_theme"]], on=["d2_dt", "plate"], how="left")

    # Remaining exact scoring components
    seal_time = hist_fb["first_seal_time"].fillna("99:99:99")
    open_cnt = hist_fb["open_board_count"].fillna(0)
    dd20 = hist_fb["f_dd20_d0"].fillna(0.90).values
    clean_brk60 = hist_fb["clean_brk60"].values == 1

    is_gran = hist_fb["is_pioneer_word"] | hist_fb["has_new_term"] | hist_fb["own_new_term"] | (hist_fb["sub_cluster_cnt"] >= 2)
    hist_fb["t_is_gran"] = np.where(is_gran, 15.0, 0.0)
    hist_fb["t_s_elo_tier"] = np.where(hist_fb["s_elo"] >= 105.0, 10.0, np.where(hist_fb["s_elo"] <= 95.0, -10.0, 0.0))
    wk_mask = hist_fb["gap_days"] >= 3
    hist_fb["t_wk_mask"] = np.where(wk_mask, 10.0, 0.0)
    hist_fb["t_f3_notice_bad"] = np.where(hist_fb["notice_bad"], -35.0, 0.0)

    common_ok = hist_fb["is_buyable_open"] & (~hist_fb["nuclear_halt"]) & (~hist_fb["promo_freeze"])
    pass_l1 = ~hist_fb["is_event_basket"]
    pass_l2 = ~hist_fb["is_dying_pulse"]
    pass_l3 = (hist_fb["plate_fb_cnt"] <= 1) | ((hist_fb["plate_peers_open_avg"] >= -0.010) & ((hist_fb["plate_d2_open_avg"] >= -0.005) | (hist_fb["plate_high_open_cnt"] >= 2)))
    pass_ac = ~(hist_fb["p_sz"] > 35) & (~hist_fb["notice_bad"])
    thr_vec = np.where(hist_fb["mkt_seal_rate"] > 0.75, 304.8 + 25.0, 304.8)

    in_std_buy_win = common_ok & ((wk_mask & hist_fb["d2_o_pct"].between(0.020, 0.088)) | ((~wk_mask) & hist_fb["d2_o_pct"].between(0.022, 0.078)))
    is_front_lock = hist_fb["d2_is_yizi"] | ((~wk_mask) & (hist_fb["d2_o_pct"] > 0.078)) | (wk_mask & (hist_fb["d2_o_pct"] > 0.088))
    hist_fb["_is_front_lock"] = is_front_lock.astype(int)
    hist_fb["front_lock_cnt"] = hist_fb.groupby(["d2_dt", "plate"])["_is_front_lock"].transform("sum")
    hist_fb["mkt_yizi_cnt"] = hist_fb.groupby("d2_dt")["d2_is_yizi"].transform("sum").fillna(0).astype(int)
    hist_fb["_true_buy_o"] = np.where(in_std_buy_win, hist_fb["d2_o_pct"], -9.99)
    hist_fb["true_buy_rk"] = hist_fb.groupby(["d2_dt", "plate"])["_true_buy_o"].rank(ascending=False, method="min")

    has_distinct_sub = (hist_fb["p_sz"] >= 8) & (hist_fb["r_short"] != hist_fb["plate"]) & (hist_fb["r_short"] != "其他") & (hist_fb["r_short"] != "")
    hist_fb["t_true_rk_bonus"] = np.where(
        hist_fb["true_buy_rk"] == 1, 35.0,
        np.where(has_distinct_sub & (hist_fb["subbranch_rk"] == 1), 24.0, np.where(hist_fb["true_buy_rk"] == 2, 8.0, -25.0)),
    )
    hist_fb["t_mkt_open_rk"] = np.where(hist_fb["buyable_mkt_open_rk"] <= 3, 20.0, np.where(hist_fb["buyable_mkt_open_rk"] <= 6, 12.0, 0.0))
    hist_fb["t_open_lead"] = np.where(hist_fb["buy_open_lead"] >= 0.020, 22.0, np.where(hist_fb["buy_open_lead"] >= 0.010, 12.0, 0.0))
    hist_fb["t_plate_d2_yizi"] = np.where(hist_fb["plate_d2_yizi_cnt"] >= 1, 10.0, 0.0)
    hist_fb["t_open_sweet"] = np.where(hist_fb["d2_o_pct"].between(0.040, 0.082), 20.0, np.where(hist_fb["d2_o_pct"].between(0.018, 0.040), 12.0, 0.0))

    csrc_sec = [str(c)[:3] if str(c) else "UNK" for c in hist_fb["csrc_ind"]]
    is_hard_tech = hist_fb["plate"].astype(str).str.contains(r"(?:机器人|减速器|工业母机|芯片|半导体|光通信|算力|人工智能|AI|软件|信创|华为|消费电子|PCB|通信|数据|数字|智能驾驶|无人驾驶)", regex=True).values
    has_ma_hard = (hist_fb["notice_hard"] | hist_fb["is_ma"]).values
    is_pure_outsider = np.array([ht and (cs in u12.CSRC_PURE_OUTSIDER) and (not hm) for ht, cs, hm in zip(is_hard_tech, csrc_sec, has_ma_hard)], dtype=bool)
    hist_fb["t_name_sub20"] = np.where(is_pure_outsider, -20.0, 0.0)

    flc, tbrk, myz = hist_fb["front_lock_cnt"].values, hist_fb["true_buy_rk"].values, hist_fb["mkt_yizi_cnt"].values
    is_super_wave = (hist_fb["rk_theme"] == 1) & (hist_fb["p_sz"] >= 8) & (tbrk == 1)
    hist_fb["t_y_v17"] = np.select(
        [(flc == 1) & (tbrk == 1) & np.isin(myz, [1, 2]), (flc == 1) & (tbrk == 1), (flc == 1) & (tbrk >= 2), (flc >= 2) & is_super_wave, (flc == 2) & (~is_super_wave), (flc >= 3) & (~is_super_wave), (flc == 0) & (myz == 0) & (~has_ma_hard)],
        [8.0, 0.0, 0.0, 5.0, -15.0, -22.0, -5.0],
        default=0.0,
    )

    daily_records = []
    for d, grp in hist_fb.groupby("d2_dt"):
        buyable = grp[grp["is_buyable_open"] & (~grp["nuclear_halt"]) & (~grp["promo_freeze"])]
        ho = buyable[buyable["d2_o_pct"] >= 0.055]
        daily_records.append({"date": d, "rate_ho_zt": (ho["d2_is_zt"].sum() / len(ho)) if len(ho) > 0 else np.nan})
    df_daily_s = pd.DataFrame(daily_records).sort_values("date").reset_index(drop=True)
    df_daily_s["roll20_ho_zt"] = df_daily_s["rate_ho_zt"].shift(1).rolling(20, min_periods=5).mean().fillna(0.45)
    roll20_vec = hist_fb["d2_dt"].map(df_daily_s.set_index("date")["roll20_ho_zt"].to_dict()).fillna(0.45).values
    hist_fb["t_q_pen"] = -np.where((~wk_mask.values) & (hist_fb["d2_o_pct"].values < np.where(roll20_vec < 0.45, 0.035, 0.031)), np.where(roll20_vec < 0.45, 25.0, 15.0), 0.0)
    hist_fb["t_d_ov"] = np.where((~clean_brk60) & (dd20 <= 0.82), -10.0, 0.0)
    hist_fb["t_is_ht"] = np.where((open_cnt == 1) & (seal_time <= "10:30:00") & (hist_fb["d1_seal_tightness"] >= 38.0), 5.0, 0.0)
    hist_fb["t_has_ir"] = np.where(hist_fb["has_ir_pit"], 5.0, 0.0)

    daily_t1 = pg_m[pg_m["rk_theme"] == 1].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
    daily_t2 = pg_m[pg_m["rk_theme"] == 2].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
    daily_t3 = pg_m[pg_m["rk_theme"] == 3].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
    hist_fb["t_climax_pen"] = np.where(hist_fb["mkt_zt_cnt"] >= 100, -15.0, np.where(hist_fb["mkt_zt_cnt"] >= 95, -10.0, 0.0))
    hist_fb["t_seal_pen"] = np.where(hist_fb["mkt_seal_rate"] >= 0.80, -10.0, 0.0)
    hist_fb["t_cap_pen"] = np.where((hist_fb["plate_d2_yizi_cnt"] >= 1) & (hist_fb["mcap"] > 90.0), -25.0, 0.0)
    _t1m = hist_fb["d2_dt"].map(daily_t1["p_theme_med"].to_dict()).fillna(0.0).values
    _t3m = hist_fb["d2_dt"].map(daily_t3["p_theme_med"].to_dict()).fillna(0.0).values
    v18_dom_t3 = (_t1m >= 65.0) & (_t1m - _t3m >= 35.0) & (_t3m < 42.0)
    hist_fb["t_t3_pen"] = np.where(v18_dom_t3 & (hist_fb["rk_theme"].values >= 3), -15.0, 0.0)

    # Gate components for exact pass evaluation
    p_tight = (hist_fb["d1_seal_tightness"] >= 37.0).values
    open_in_win = ((wk_mask & hist_fb["d2_o_pct"].between(0.020, 0.088)) | ((~wk_mask) & hist_fb["d2_o_pct"].between(0.022, 0.078))).values
    pass_nd_true = (~((hist_fb["p_sz"] >= 2) & (hist_fb["true_buy_rk"] >= 3))) & (~((hist_fb["plate_d2_yizi_cnt"] >= 1) & (hist_fb["d1_seal_tightness"] < 15.0)))
    base_gate = (common_ok & pass_l1 & pass_l2 & pass_l3 & pass_nd_true & pass_ac).values & p_tight
    m_t2_base = (
        common_ok & (hist_fb["p_sz"] == 1)
        & (hist_fb["is_pioneer_word"] | hist_fb["notice_hard"] | hist_fb["is_ma"] | hist_fb["has_new_term"] | hist_fb["own_new_term"])
        & hist_fb["d2_o_pct"].between(0.035, 0.078) & (hist_fb["buyable_mkt_open_rk"] <= 3)
        & (hist_fb["d1_seal_tightness"] >= 15.0) & ((hist_fb["f_dd20_d0"] <= 0.88) | (hist_fb["clean_brk60"] == 1))
    ).values & pass_l2.values & p_tight

    # Prior component sum + Quant component sum
    prior_cols = ["t_rk_c", "t_psz", "t_has_new", "t_own_new", "t_spark", "t_nh_c", "t_is_ma", "t_is_tech", "t_gap20", "t_tscore", "t_selo_sc", "t_is_gran", "t_s_elo_tier", "t_wk_mask", "t_f3_notice_bad", "t_name_sub20"]
    quant_cols = ["t_sc_mcap", "t_sc_amt", "t_eff_dd20", "t_eff_dd60", "t_eff_nshape", "t_eff_pos20", "t_eff_brk60", "t_sc_d0", "t_sc_ret10", "t_sc_to", "t_sc_vol", "t_sc_mkt_seal", "t_sc_mkt_dt", "t_sc_mkt_zt", "t_true_rk_bonus", "t_mkt_open_rk", "t_open_lead", "t_plate_d2_yizi", "t_open_sweet", "t_q_pen", "t_d_ov", "t_is_ht", "t_has_ir"]
    ov_cols = ["t_y_v17", "t_climax_pen", "t_seal_pen", "t_cap_pen", "t_t3_pen"]

    hist_fb["rec_s_prior_wk"] = hist_fb[[c for c in prior_cols if c != "t_name_sub20"]].sum(axis=1)
    hist_fb["rec_score_active"] = hist_fb[prior_cols + quant_cols + ov_cols].sum(axis=1)
    hist_fb["u12_base_gate"] = base_gate
    hist_fb["u12_open_in_win"] = open_in_win
    hist_fb["u12_m_t2_base"] = m_t2_base
    hist_fb["u12_wk_mask"] = wk_mask.values
    hist_fb["u12_thr_vec"] = thr_vec
    hist_fb["u12_d2_o_pct"] = hist_fb["d2_o_pct"].values
    hist_fb["u12_cat_ok"] = (hist_fb["notice_hard"] | hist_fb["is_ma"] | hist_fb["is_pioneer_word"] | hist_fb["has_new_term"] | hist_fb["own_new_term"]).values
    hist_fb["u12_fb_dom295_base"] = base_gate & open_in_win & np.isin(hist_fb["rk_theme"].fillna(99).values, [2, 3]) & (tbrk == 1) & (hist_fb["xq_pre_d2"].values < 4) & (hist_fb["f_pos20_d0"].fillna(0.5).values <= 0.40) & hist_fb["u12_cat_ok"].values & (hist_fb["lhb_lh_cnt_d1"].values == 0) & (~(hist_fb["surf_yz_d1"].values == 1))
    hist_fb["u12_is_mon"] = wk_mask.values & hist_fb["d2_o_pct"].between(0.015, 0.090).values & base_gate

    # Save exact match onto df12_ref rows!
    hist_fb["code"] = hist_fb["c6"].astype(str).str.zfill(6)
    hist_fb["buy_date"] = hist_fb["d2_dt"].astype(str).str[:10]
    keep_cols = ["buy_date", "code", "plate", "rk_theme", "true_buy_rk", "p_sz", "s_elo", "d2_is_zt", "d2_o_pct",
                 "rec_s_prior_wk", "rec_score_active", "u12_base_gate", "u12_open_in_win", "u12_m_t2_base",
                 "u12_wk_mask", "u12_thr_vec", "u12_d2_o_pct", "u12_cat_ok", "u12_fb_dom295_base", "u12_is_mon",
                 "t_raw_dd20", "t_raw_pos20", "t_brk60_delta", "clean_brk60"] + prior_cols + quant_cols + ov_cols
    df_sub = df12_ref[df12_ref["buy_date"] <= end_cutoff][["buy_date", "code", "s12_score_active", "orig_score", "v20_pen"]].copy()
    df_sub["code"] = df_sub["code"].astype(str).str.zfill(6)
    m = df_sub.merge(hist_fb[keep_cols].drop_duplicates(["buy_date", "code"]), on=["buy_date", "code"], how="left")
    m["t_v20_fb20_pen"] = m["orig_score"].astype(float) - m["s12_score_active"].astype(float)
    m["rec_orig_score"] = m["rec_score_active"] + m["t_v20_fb20_pen"]
    max_d_act = float((m["rec_score_active"] - m["s12_score_active"]).abs().max())
    max_d_ori = float((m["rec_orig_score"] - m["orig_score"]).abs().max())
    print(f"  [1to2 Extract cutoff={end_cutoff}] matched={len(m)}, max_diff_active={max_d_act:.6f}, max_diff_orig={max_d_ori:.6f} ({time.time()-t0:.1f}s)", flush=True)
    assert max_d_act < 0.02 and max_d_ori < 0.02, f"1to2 reconstruction drift: {max_d_act}, {max_d_ori}"
    return m


def build_daily_by_code_5y(needed_codes: set[str], pq_full: pd.DataFrame, max_dt: str) -> dict[str, dict[str, Any]]:
    """Build 5Y daily_by_code compatible with intraday_sell_engine from a_daily + a_delisted_daily."""
    if not needed_codes:
        return {}
    d_window = sorted(pq_full[(pq_full["date"] >= "2021-10-01") & (pq_full["date"] <= max_dt)]["date"].unique())
    d2i = {d: i for i, d in enumerate(d_window)}
    T = len(d_window)
    tks = sorted({f"{c}.SH" for c in needed_codes} | {f"{c}.SZ" for c in needed_codes})
    parts = []
    for p_pq in [SIM / "data/cn_hk_price_db/a_daily.parquet", SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"]:
        if p_pq.exists():
            part = ds.dataset(p_pq, format="parquet").scanner(
                columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"],
                filter=(ds.field("date") >= pd.Timestamp("2021-09-15")) & (ds.field("date") <= pd.Timestamp(max_dt)) & ds.field("ticker").isin(tks),
            ).to_table().to_pandas()
            if not part.empty:
                parts.append(part)
    if not parts:
        return {}
    df_ad = pd.concat(parts, ignore_index=True)
    df_ad["c6"] = df_ad["ticker"].astype(str).str[:6].str.zfill(6)
    df_ad["dt"] = df_ad["date"].dt.strftime("%Y-%m-%d")
    df_ad = df_ad[df_ad["dt"] <= max_dt].sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"], keep="last")

    out_dbc = {}
    for c6 in sorted(needed_codes):
        sub = df_ad[df_ad["c6"] == c6].set_index("dt")
        o_r = np.zeros(T); h_r = np.zeros(T); l_r = np.zeros(T); c_r = np.zeros(T)
        ao = np.zeros(T); ah = np.zeros(T); al = np.zeros(T); ac = np.zeros(T); pac = np.zeros(T)
        adjf = np.ones(T); ht = np.zeros(T, dtype=bool); is_zt = np.zeros(T, dtype=bool); is_ldt = np.zeros(T, dtype=bool)
        zt_px = np.full(T, np.nan); dt_px = np.full(T, np.nan)
        lim = 0.20 if c6.startswith(("30", "688", "689")) else 0.10
        prev_ac = np.nan
        for i, dt_s in enumerate(d_window):
            if dt_s in sub.index:
                r = sub.loc[dt_s]
                vol = float(r["volume"] or 0.0)
                op, hi, lo, cl = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
                acl = float(r["adj_close"]) if pd.notna(r["adj_close"]) and float(r["adj_close"]) > 0 else cl
                af = (acl / cl) if cl > 0 else 1.0
                has_t = (vol > 0 and cl > 0 and op > 0)
                o_r[i], h_r[i], l_r[i], c_r[i] = op, hi, lo, cl
                adjf[i] = af
                ao[i], ah[i], al[i], ac[i] = op * af, hi * af, lo * af, acl
                ht[i] = has_t
                if np.isfinite(prev_ac) and af > 0:
                    pac[i] = prev_ac
                    pre_raw = prev_ac / af
                    zp = float(np.floor(pre_raw * (1.0 + lim) * 100.0 + 0.5) / 100.0)
                    dp = float(np.floor(pre_raw * (1.0 - lim) * 100.0 + 0.5) / 100.0)
                    zt_px[i], dt_px[i] = zp, dp
                    if has_t:
                        is_zt[i] = (cl >= zp - 0.005)
                        is_ldt[i] = (hi <= dp + 0.005) and (lo <= dp + 0.005)
                if has_t:
                    prev_ac = acl
            elif np.isfinite(prev_ac):
                pac[i] = prev_ac
        out_dbc[c6] = {
            "dates": d_window, "d2i": d2i,
            "open_raw": o_r, "high_raw": h_r, "low_raw": l_r, "close_raw": c_r,
            "ao": ao, "ah": ah, "al": al, "ac": ac, "pac": pac, "adjf": adjf,
            "ht": ht, "is_zt": is_zt, "is_ldt": is_ldt, "zt_px": zt_px, "dt_px": dt_px,
        }
    return out_dbc


def build_4to5_pool_and_sim(c_aug: dict[str, Any], pq_full: pd.DataFrame, max_dt: str, allow_baostock: bool = True, tf_dbc: dict[str, Any] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build complete 4to5 B6 pool (`n=321` + `2026-11-12 603366` + TF `2026-11-25 002579`),
    extract ALL 19 individual sub-rules (`100 + sum == score`), preload missing daily_by_code & b5m,
    and run exact `ise.sim_trade_causal(..., '4to5')` at 30bps and 80bps.
    """
    df45_raw = pd.read_parquet(SIM / "backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
    b6 = df45_raw[(df45_raw["buy_date"] >= "2021-11-16") & (df45_raw["buy_date"] <= min(max_dt, "2026-11-16")) & (df45_raw["B6_auc_sweet_2_7_bought"] == 1)].copy()
    b6["c6"] = b6["code"].astype(str).str.zfill(6)
    b6["buy_date"] = b6["buy_date"].astype(str).str[:10]

    # Also add 2026-11-12 603366 if max_dt >= 2026-11-12 (in ep45!) and TF 2026-11-25 002579 if max_dt > 2026-11-16
    extra_cands = []
    if max_dt >= "2026-11-12":
        c11_p = AUDIT_DIR / "_tmp_caches/day_2026-11-11/4to5_premarket_cache.json"
        if c11_p.exists():
            obj11 = json.loads(c11_p.read_text(encoding="utf-8"))
            for c in obj11.get("candidates", []):
                c6 = str(c.get("code", "")).zfill(6)
                if c6 == "603366" and not ((b6["buy_date"] == "2026-11-12") & (b6["c6"] == "603366")).any():
                    r_pq = pq_full[(pq_full["date"] == "2026-11-12") & (pq_full["code6"] == "603366")].iloc[0]
                    op11 = float(r_pq["open"])
                    tp11 = float(c.get("tight_px", op11 * 1.23) or (op11 * 1.23))
                    extra_cands.append({
                        **c, "buy_date": "2026-11-12", "sig_date": "2026-11-11", "c6": "603366",
                        "B6_auc_sweet_2_7_px": op11, "open_pct": float(r_pq["open_ret"]),
                        "tighter_headroom_pit": tp11 / op11 - 1.0 if op11 > 0 else 0.0,
                        "buyable_open": True, "is_top1_4b_open": 1, "b4_rival_cnt": 1, "is_sole_4b": 0,
                        "has_tox_notice": bool(c.get("has_tox_strict", False)),
                        "f_s_reg_10d": bool(c.get("has_stock_reg", False)), "has_stock_reg": int(bool(c.get("has_stock_reg", False))),
                        "d4_blown_pm_5m": bool(c.get("d4_blown_pm", False)), "d4_blown_pm_proxy": False,
                        "B6_auc_sweet_2_7_bought": 1, "ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff": np.nan,
                    })
    if max_dt > "2026-11-16":
        c24_p = AUDIT_DIR / "_tmp_caches/day_2026-11-24/4to5_premarket_cache.json"
        if c24_p.exists():
            obj24 = json.loads(c24_p.read_text(encoding="utf-8"))
            for c in obj24.get("candidates", []):
                c6 = str(c.get("code", "")).zfill(6)
                if c6 == "002579":
                    r_pq = pq_full[(pq_full["date"] == "2026-11-25") & (pq_full["code6"] == "002579")].iloc[0]
                    op24 = float(r_pq["open"])
                    tp24 = float(c.get("tight_px", op24 * 1.26) or (op24 * 1.26))
                    extra_cands.append({
                        **c, "buy_date": "2026-11-25", "sig_date": "2026-11-24", "c6": "002579",
                        "B6_auc_sweet_2_7_px": op24, "open_pct": float(r_pq["open_ret"]),
                        "tighter_headroom_pit": tp24 / op24 - 1.0 if op24 > 0 else 0.0,
                        "buyable_open": True, "is_top1_4b_open": 1, "b4_rival_cnt": 1, "is_sole_4b": 1,
                        "has_tox_notice": bool(c.get("has_tox_strict", False)),
                        "f_s_reg_10d": bool(c.get("has_stock_reg", False)), "has_stock_reg": int(bool(c.get("has_stock_reg", False))),
                        "d4_blown_pm_5m": bool(c.get("d4_blown_pm", False)), "d4_blown_pm_proxy": False,
                        "B6_auc_sweet_2_7_bought": 1, "ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff": np.nan,
                    })
    if extra_cands:
        b6 = pd.concat([b6, pd.DataFrame(extra_cands)], ignore_index=True)
        for bc in ("has_tox_notice", "has_stock_reg", "f_s_reg_10d", "d4_blown_pm_5m", "d4_blown_pm_proxy", "buyable_open", "is_sole_4b"):
            if bc in b6.columns:
                b6[bc] = b6[bc].fillna(False)

    # Preload real tox notices strictly <= max_dt
    df_tox_raw = pd.read_parquet(SIM / "data/pit_reg_tox_notices_5y_complete.parquet")
    df_tox_real = df_tox_raw[df_tox_raw["title"].astype(str).str.contains(f45.TOX_STRICT_RE)].copy()
    df_tox_real["sec_code"] = df_tox_real["sec_code"].astype(str).str.zfill(6)
    df_tox_real["pub_datetime_cst"] = df_tox_real["pub_datetime_cst"].astype(str)
    df_tox_real = df_tox_real[df_tox_real["pub_datetime_cst"] <= f"{max_dt} 09:25:00"].copy()

    # Preload missing daily_by_code from a_daily + a_delisted_daily (strictly <= max_dt)
    needed_codes = set(b6["c6"].unique())
    miss_codes = {c for c in needed_codes if c not in c_aug["daily_by_code"]}
    daily_aug = dict(c_aug["daily_by_code"])
    if miss_codes:
        daily_aug.update(build_daily_by_code_5y(miss_codes, pq_full, max_dt))
    # Ensure TF tickers (like 002579) have full 2021-10-01..max_dt history without truncating pre-Aug-2026 dates!
    if max_dt > "2026-11-16":
        tf_codes = {str(r["c6"]).zfill(6) for r in extra_cands}
        if tf_codes:
            daily_aug.update(build_daily_by_code_5y(tf_codes, pq_full, max_dt))

    raw_open_map = {}
    needed_pairs = set()
    bs_needed = set()
    cal_use = sorted(pq_full[pq_full["date"] <= max_dt]["date"].unique()) if max_dt > "2026-11-16" else c_aug["cal_5y"]
    d2i_use = {d: i for i, d in enumerate(cal_use)}
    pq_lu = pq_full[pq_full["date"] <= max_dt].set_index(["code6", "date"])
    for c6 in needed_codes:
        dc = daily_aug.get(c6)
        if dc is None:
            continue
        for i_d, d_s in enumerate(dc["dates"]):
            op = float(dc["open_raw"][i_d])
            if op > 0:
                raw_open_map[(c6, d_s)] = op
    for r in b6.itertuples(index=False):
        c6 = str(r.c6).zfill(6)
        bd = str(r.buy_date)[:10]
        i0 = d2i_use.get(bd)
        if i0 is None:
            continue
        for off in range(0, 7):
            if i0 + off < len(cal_use):
                needed_pairs.add((c6, cal_use[i0 + off]))
        if (c6, bd) in pq_lu.index:
            row0 = pq_lu.loc[(c6, bd)]
            if bool(row0["is_zt"]):
                for off in range(1, 8):
                    if i0 + off >= len(cal_use):
                        break
                    dk = cal_use[i0 + off]
                    if (c6, dk) not in pq_lu.index:
                        break
                    rk = pq_lu.loc[(c6, dk)]
                    pc = float(rk["pre_close"])
                    if pc > 0 and float(rk["high"]) / pc >= 1.083 and not bool(rk["is_zt"]):
                        bs_needed.add((c6, dk))
                    if not bool(rk["is_zt"]):
                        break

    extra_5m = list(s0.LOCAL_5M_FILES) + [
        SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/bs_5m_rebuild_backfill.parquet",
        SIM / "backtests_astock2/_archive/20261116/old_phase1_phase2_supersede/p2_4to5/cand_4to5_5m_bars.parquet",
        SIM / "backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet",
        SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet",
        SIM / "backtests_astock2/data_5y/cand_3to4_5m_bars.parquet",
        SIM / "backtests_astock/rd_new_frontiers_20261202/tail_1455_micro_rev_basket_10r/_cache/r8_baostock_5m_is_val.parquet",
        SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2/_cache/r2_trades_5m.parquet",
        SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus/_cache/e3h_5m_bars_full.parquet",
        SIM / "backtests_astock/rd_10round_20261202/e2_monster_wave2_10r/_cache/is21_trades_5m.parquet",
        SIM / "backtests_astock/rd_10round_20261202/e3_20cm_ignite_10r/_cache/r10_5m_bars_vault.parquet",
    ]
    bs_local_p = CACHE_DIR / "bs_5m_4to5_patch.parquet"
    if bs_local_p.exists():
        extra_5m.append(bs_local_p)

    b5m_aug = {k: v for k, v in c_aug["b5m"].items() if k[1] <= max_dt}
    missing = {p for p in needed_pairs if p[1] <= max_dt and p not in b5m_aug}
    miss_codes = {c for c, _ in missing}
    miss_dts = {d for _, d in missing}
    for fp in extra_5m:
        if not fp.exists() or not missing:
            continue
        pf_cols = set(ds.dataset(fp).schema.names)
        cc = "c6" if "c6" in pf_cols else ("code" if "code" in pf_cols else None)
        dc = "date" if "date" in pf_cols else ("dt" if "dt" in pf_cols else None)
        hc = "hhmm_int" if "hhmm_int" in pf_cols else ("hhmm" if "hhmm" in pf_cols else None)
        if not (cc and dc and hc and {"open", "high", "low", "close"}.issubset(pf_cols)):
            continue
        req = [cc, dc, hc, "open", "high", "low", "close"] + [x for x in ("volume", "amount") if x in pf_cols]
        df_f = pd.read_parquet(fp, columns=req)
        df_f["_c6"] = df_f[cc].astype(str).str[:6].str.zfill(6)
        df_f = df_f[df_f["_c6"].isin(miss_codes)].copy()
        if df_f.empty:
            continue
        df_f["_dt"] = df_f[dc].astype(str).str[:10]
        df_f = df_f[df_f["_dt"].isin(miss_dts) & (df_f["_dt"] <= max_dt)].copy()
        if df_f.empty:
            continue
        df_f["_hh"] = df_f[hc].astype(str).str.replace(":", "").str[:4].astype(int) if df_f[hc].dtype == object else df_f[hc].astype(int)
        if "volume" not in df_f.columns:
            df_f["volume"] = 0.0
        if "amount" not in df_f.columns:
            df_f["amount"] = 0.0
        for (c6, dt), grp in df_f.sort_values(["_c6", "_dt", "_hh"]).groupby(["_c6", "_dt"], sort=False):
            k = (c6, dt)
            if k in missing:
                arr = grp[["_hh", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                if len(arr) >= 2:
                    b5m_aug[k] = s0._scale_bars(arr, raw_open_map.get(k))
                    missing.discard(k)

    still_miss = sorted(p for p in missing if p in bs_needed and p[1] <= max_dt)
    if allow_baostock and still_miss:
        print(f"    [4to5 Baostock] Fetching {len(still_miss)} critical ZT-break pairs...", flush=True)
        bs_old = pd.read_parquet(bs_local_p) if bs_local_p.exists() else pd.DataFrame()
        new_rows = []
        bs.login()
        try:
            for c6, dt in still_miss:
                pref = "sh" if c6.startswith(("6", "9")) else "sz"
                rs = bs.query_history_k_data_plus(f"{pref}.{c6}", "date,time,open,high,low,close,volume,amount", start_date=dt, end_date=dt, frequency="5", adjustflag="3")
                while rs.error_code == "0" and rs.next():
                    row_b = rs.get_row_data()
                    new_rows.append({"c6": c6, "dt": row_b[0], "hhmm": int(str(row_b[1])[8:12]),
                                     "open": float(row_b[2]), "high": float(row_b[3]), "low": float(row_b[4]), "close": float(row_b[5]),
                                     "volume": float(row_b[6] or 0.0), "amount": float(row_b[7] or 0.0)})
        finally:
            bs.logout()
        if new_rows:
            df_new = pd.DataFrame(new_rows)
            pd.concat([bs_old, df_new], ignore_index=True).drop_duplicates(["c6", "dt", "hhmm"]).to_parquet(bs_local_p, index=False)
            for (c6, dt), grp in df_new.sort_values(["c6", "dt", "hhmm"]).groupby(["c6", "dt"], sort=False):
                arr = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                if len(arr) >= 2:
                    b5m_aug[(c6, dt)] = s0._scale_bars(arr, raw_open_map.get((c6, dt)))

    c_aug_45 = {**c_aug, "cal_5y": cal_use, "max_dt": max_dt, "daily_by_code": daily_aug, "b5m": b5m_aug}

    holders_raw = json.loads(Path(f45.HOLDERS_PATH).read_text(encoding="utf-8"))
    cal_set = set(cal_use)
    cfg45, s45_t1 = V232_STRAT_CFGS["4to5"]

    rows_out = []
    for r in b6.to_dict("records"):
        c6 = str(r["c6"]).zfill(6)
        bd = str(r["buy_date"])[:10]
        sd = str(r.get("sig_date", bd))[:10]
        h_recs = [x for x in holders_raw.get(c6, []) if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0]) <= sd]
        lock = float(max(h_recs, key=lambda x: str(x[1]))[2]) if h_recs else float(r.get("lock_top10", 0.0) or 0.0)
        op_px = float(r.get("B6_auc_sweet_2_7_px", 0.0) or 0.0)
        op_pct = float(r.get("open_pct", 0.0) or 0.0)
        hr_pit = float(r.get("tighter_headroom_pit", 0.0) or 0.0)
        d90_s = (pd.Timestamp(bd) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        t_sub = df_tox_real[(df_tox_real["sec_code"] == c6) & (df_tox_real["pub_datetime_cst"] >= d90_s) & (df_tox_real["pub_datetime_cst"] <= bd + " 09:25:00")]
        tox_fail = bool(not t_sub.empty) or (bool(r.get("has_tox_strict", False)) if pd.notna(r.get("has_tox_strict")) else False)
        reg_fail = bool(r.get("f_s_reg_10d", False) or (float(r.get("has_stock_reg", 0) or 0) > 0))
        blown_fail = bool(r.get("d4_blown_pm_5m", False) or r.get("d4_blown_pm_proxy", False))
        buy_ok = (r.get("buyable_open") is True) and (not tox_fail) and (not reg_fail) and (hr_pit >= 0.12) and (not blown_fail) and (0.020 <= op_pct <= 0.075)
        dow_v = int(r.get("dow") if pd.notna(r.get("dow")) else datetime.date.fromisoformat(bd).isoweekday())
        mo_v = int(r.get("buy_month") if pd.notna(r.get("buy_month")) else int(bd[5:7]))

        # Exact RD048 step1_gem1_4to5_polish.py::score_fixed_4to5 decomposition (100 + sum of 19 rules == ep45!)
        if buy_ok:
            real_mcap = float(r.get("real_free_mcap", 20.0) or 20.0)
            f49 = 8.0 if (lock >= 50.0 and 12.0 <= real_mcap <= 35.0) else (3.0 if (lock >= 45.0 or real_mcap >= 45.0) else -8.0)
            f58 = 6.0 if hr_pit >= 0.25 else (4.0 if hr_pit >= 0.22 else 0.0)
            max_b = int(r.get("mkt_max_board_prev", 4) or 4)
            st_sc = 5.0 if max_b == 4 else (2.0 if max_b == 5 else (-5.0 if max_b >= 6 else 0.0))
            rival_cnt = int(r.get("b4_rival_cnt", 1) or 1)
            is_sole = int(r.get("is_sole_4b", 0) or 0) == 1
            top1_flag = int(r.get("is_top1_4b_open", 0) or 0) == 1
            rv_sc = 6.0 if is_sole else (3.0 if (top1_flag and rival_cnt < 2) else -5.0)
            d4_s34 = float(r.get("d4_v34_score", -999.0) or -999.0)
            lg_v34 = 5.0 if ((82.0 <= d4_s34 <= 89.0) and is_sole) else 0.0
            lg_held = 4.0 if bool(r.get("is_held_3to4", False)) else 0.0
            d4_op = float(r.get("d4_open_pct", 0.0) or 0.0)
            d4_buy = bool(r.get("d4_buyable_open", True))
            d3_yz = bool(r.get("d3_prev_is_yizi", False))
            lg_yz_sw = 3.0 if (((d4_op > 0.092) or (not d4_buy) or d3_yz) and (0.020 <= op_pct <= 0.060)) else 0.0
            obc = int(r.get("open_board_count", 0) or 0)
            d3_obc = int(r.get("d3_open_board_count", 0) or 0)
            to_r = float(r.get("to_ratio_d4_d3", 1.0) or 1.0)
            lg_obc_tr = 3.0 if ((obc >= 1) and (d3_obc >= 1) and (0.70 <= to_r <= 1.35)) else 0.0
            lhb_quant = -5.0 if int(r.get("f_d4_quant_sell", 0) or 0) >= 1 else 0.0
            lhb_inst = -3.0 if int(r.get("f52_d4_inst_sell", 0) or 0) >= 1 else 0.0
            lhb_topyz = -3.0 if bool(r.get("f50_d4_top_yz_new_buy", False)) else 0.0
            lhb_lh3 = -6.0 if int(r.get("f51_d4_lh_cnt", 0) or 0) >= 3 else 0.0
            env_p3b = -6.0 if int(r.get("plate_3b_cnt", 0) or 0) >= 1 else 0.0
            px_d4 = float(r.get("px_d4", r.get("close", 0.0)) or 0.0)
            env_px20 = -6.0 if px_d4 > 20.0 else 0.0
            env_nuke = -3.0 if int(r.get("d4_mkt_nuke_cnt", 0) or 0) >= 1 else 0.0
            env_f47 = 6.0 if float(r.get("f47_reb_zt_r10", 0.0) or 0.0) >= 0.20 else 0.0
            env_mon = 6.0 if (dow_v == 1 or bool(r.get("is_post_holiday_or_mon_pit", False))) else 0.0
            env_thufri = -3.0 if (env_mon == 0.0 and dow_v in (4, 5)) else 0.0
            env_janmay = -6.0 if mo_v in (1, 5) else 0.0
            sc_val = 100.0 + f49 + f58 + st_sc + rv_sc + lg_v34 + lg_held + lg_yz_sw + lg_obc_tr + lhb_quant + lhb_inst + lhb_topyz + lhb_lh3 + env_p3b + env_px20 + env_nuke + env_f47 + env_mon + env_thufri + env_janmay
        else:
            sc_val = -999.0
            f49=f58=st_sc=rv_sc=lg_v34=lg_held=lg_yz_sw=lg_obc_tr=lhb_quant=lhb_inst=lhb_topyz=lhb_lh3=env_p3b=env_px20=env_nuke=env_f47=env_mon=env_thufri=env_janmay = 0.0

        # Run V25 causal exit sim
        s_in = {"buy_date": bd, "buy_hhmm": 925, "c6": c6, "code": c6, "name": str(r.get("name", "")),
                "score": float(sc_val), "score_v231": float(sc_val)}
        sim30 = ise.sim_trade_causal(s_in, "4to5", c_aug_45, cfg45, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=s45_t1)
        sim80 = ise.sim_trade_causal(s_in, "4to5", c_aug_45, cfg45, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=s45_t1)

        rows_out.append({
            "buy_date": bd, "c6": c6, "code": c6, "name": str(r.get("name", "")),
            "gate_ok": bool(buy_ok), "orig_score": float(sc_val), "orig_pass": bool(buy_ok and sc_val >= 114.0),
            "open_pct": op_pct,
            "net_ret_030": float(sim30["net_ret"]), "net_ret_080": float(sim80["net_ret"]),
            "exit_date": sim30["exit_date"], "exit_hhmm": int(sim30["exit_hhmm"]),
            "exit_reason": sim30["exit_reason"], "mtm_030": sim30["mtm_pairs_json"], "mtm_080": sim80["mtm_pairs_json"],
            "ret_raw_b6_030": float(r["ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff"]) - 0.0030 if pd.notna(r.get("ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff")) else np.nan,
            "f45_f49_chip": f49, "f45_f58_headroom": f58, "f45_status_lead": st_sc, "f45_rival_open": rv_sc,
            "f45_left_v34_sole": lg_v34, "f45_left_held_34": lg_held, "f45_left_yizi_sweet": lg_yz_sw, "f45_left_obc_turn": lg_obc_tr,
            "f45_lhb_quant_sell": lhb_quant, "f45_lhb_inst_sell": lhb_inst, "f45_lhb_topyz_buy": lhb_topyz, "f45_lhb_lh3": lhb_lh3,
            "f45_env_plate_3b": env_p3b, "f45_env_px_gt20": env_px20, "f45_env_mkt_nuke": env_nuke, "f45_env_f47_reb": env_f47,
            "f45_env_dow_mon": env_mon, "f45_env_dow_thufri": env_thufri, "f45_env_jan_may": env_janmay,
        })
    df45_out = pd.DataFrame(rows_out)
    return df45_out, c_aug_45


def build_raw_board_pools_for_mc(pq_full: pd.DataFrame) -> dict[str, Any]:
    """
    Build exact same-date buyable raw-pool distributions (2021-11-16..2026-12-03) for
    the 20,000-draw Same-Date Raw-Pool Monkey Control!
    """
    df = pq_full[pq_full["date"] >= "2021-11-01"].sort_values(["code6", "date"]).reset_index(drop=True)
    cal = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(cal)}
    df["d_idx"] = df["date"].map(d2i).astype(np.int32)
    adjf = np.where((df["close"] > 0) & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    df["adj_open"] = df["open"] * adjf
    df["adj_c"] = np.where(df["adj_close"] > 0, df["adj_close"], df["close"])

    g = df.groupby("code6", sort=False)
    df["prev_streak"] = g["streak"].shift(1).fillna(0).astype(int)
    df["prev2_streak"] = g["streak"].shift(2).fillna(0).astype(int)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    df["prev_is_yizi"] = g["is_yizi"].shift(1).fillna(False).astype(bool)
    df["prev_open"] = g["open"].shift(1)
    df["prev_close"] = g["close"].shift(1)
    df["prev_d_idx"] = g["d_idx"].shift(1).fillna(-99).astype(np.int32)
    df["prev2_d_idx"] = g["d_idx"].shift(2).fillna(-99).astype(np.int32)

    day_max_st = df[~df["is_st"] & df["mkt"].isin(["SH10", "SZ10"])].groupby("date")["streak"].max().to_dict()
    df["mkt_max_st"] = df["date"].map(day_max_st).fillna(0).astype(int)
    df["prev2_mkt_max_st"] = g["mkt_max_st"].shift(2).fillna(99).astype(int)

    df["t1_adj_c"] = g["adj_c"].shift(-1)
    df["t1_d_idx"] = g["d_idx"].shift(-1).fillna(-99).astype(np.int32)
    df["t5_adj_c"] = g["adj_c"].shift(-5)
    df["t5_d_idx"] = g["d_idx"].shift(-5).fillna(-99).astype(np.int32)
    valid_open = (df["adj_open"] > 0) & (df["d_idx"] - df["prev_d_idx"] <= 3)
    df["o2t1c_030"] = np.where(valid_open & (df["t1_adj_c"] > 0) & (df["t1_d_idx"] - df["d_idx"] <= 5), df["t1_adj_c"] / df["adj_open"] - 1.0 - 0.003, np.nan)
    df["o2t5c_030"] = np.where(valid_open & (df["t5_adj_c"] > 0) & (df["t5_d_idx"] - df["d_idx"] <= 10), df["t5_adj_c"] / df["adj_open"] - 1.0 - 0.003, np.nan)

    df = df[df["date"] >= "2021-11-16"].copy()
    is10 = df["mkt"].isin(["SH10", "SZ10"]) & (~df["is_st"])
    is20 = (df["mkt"] == "20cm") & (~df["is_st"])
    adj_ok = (df["d_idx"] - df["prev_d_idx"] == 1)
    non_yz_open = (~df["is_yizi"]) & (df["open"] > 0) & (df["open_ret"] < 0.097)
    non_yz20_open = (~df["is_yizi"]) & (df["open"] > 0) & (df["open_ret"] < 0.195)

    masks = {
        "1to2": is10 & adj_ok & (df["prev_streak"] == 1) & (~df["prev_is_yizi"]) & non_yz_open & df["open_ret"].between(0.020, 0.080),
        "2to3": is10 & adj_ok & (df["prev_streak"] == 2) & (~df["prev_is_yizi"]) & non_yz_open & df["open_ret"].between(-0.065, 0.025),
        "3to4": is10 & adj_ok & (df["prev_streak"] == 3) & (~df["prev_is_yizi"]) & non_yz_open & df["open_ret"].between(0.030, 0.092),
        "4to5": is10 & adj_ok & (df["prev_streak"] == 4) & non_yz_open & df["open_ret"].between(0.020, 0.075),
        "20cm": is20 & adj_ok & df["prev_is_zt"] & (~df["prev_is_yizi"]) & non_yz20_open & df["open_ret"].between(-0.100, -0.030),
        "high": is10 & adj_ok & (df["d_idx"] - df["prev2_d_idx"] == 2) & (df["prev2_streak"] >= 4) & (df["prev2_streak"] == df["prev2_mkt_max_st"]) & (~df["prev_is_zt"]) & (df["prev_close"] > df["prev_open"]) & non_yz_open & df["open_ret"].between(-0.065, 0.045),
        "fangong": is20 & adj_ok & non_yz20_open,
    }

    mc_by_strat = {}
    for st, m in masks.items():
        r_col = "o2t5c_030" if st == "fangong" else "o2t1c_030"
        sub = df[m & df[r_col].notna()][["date", r_col]].copy()
        by_dt = {dt: grp[r_col].to_numpy(dtype=np.float64) for dt, grp in sub.groupby("date", sort=False)}
        all_arr = sub[r_col].to_numpy(dtype=np.float64)
        mc_by_strat[st] = {"by_dt": by_dt, "all": all_arr, "raw_df": df[m & df["o2t1c_030"].notna()][["date", "code6", "o2t1c_030"]].copy()}

    # Global buyable non-yizi any-board o2t1c lookup by (date, code6)
    o2t1c_lu = df.set_index(["date", "code6"])["o2t1c_030"].to_dict()
    o2t5c_lu = df.set_index(["date", "code6"])["o2t5c_030"].to_dict()
    return {"mc_by_strat": mc_by_strat, "o2t1c_lu": o2t1c_lu, "o2t5c_lu": o2t5c_lu}


def main() -> None:
    t0 = time.time()
    print("[Precomp] Loading rebuild_assets_full & trunc2024...", flush=True)
    ra_full = pickle.load(open(REBUILD_DIR / "_cache/rebuild_assets_full.pkl", "rb"))
    ra_tr = pickle.load(open(REBUILD_DIR / "_cache/rebuild_assets_trunc2024.pkl", "rb"))
    feat_full = pickle.load(open(V231_DIR / "_cache/pit_features_full.pkl", "rb"))
    feat_tr = pickle.load(open(V231_DIR / "_cache/pit_features_trunc2024.pkl", "rb"))

    pq_cols = ["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "adj_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak"]
    pq_full = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=pq_cols)

    # 1. 1to2 terms (full & trunc2024, cached separately so reruns are <15s)
    u12_pair_p = CACHE_DIR / "u12_terms_pair.pkl"
    if u12_pair_p.exists():
        u12_full, u12_tr = pickle.load(open(u12_pair_p, "rb"))
        print(f"  [1to2 Cache] Loaded cached u12_full({len(u12_full)}) & u12_tr({len(u12_tr)})", flush=True)
    else:
        u12_full = extract_1to2_terms_for_cutoff("2026-11-16", ra_full["c_v22"]["pools_ext"]["1to2"])
        u12_tr = extract_1to2_terms_for_cutoff("2024-12-31", ra_tr["c_v22"]["pools_ext"]["1to2"])
        with open(u12_pair_p, "wb") as f:
            pickle.dump((u12_full, u12_tr), f, protocol=pickle.HIGHEST_PROTOCOL)

    # Check truncation drift between u12_tr and u12_full <= 2024-12-16
    m_tr12 = u12_tr[u12_tr["buy_date"] <= "2024-12-16"].sort_values(["buy_date", "code"]).reset_index(drop=True)
    m_fl12 = u12_full[u12_full["buy_date"] <= "2024-12-16"].sort_values(["buy_date", "code"]).reset_index(drop=True)
    dr12 = float((m_tr12["rec_orig_score"] - m_fl12["rec_orig_score"]).abs().max())
    print(f"  [1to2 Truncation <= 2024-12-16] n={len(m_tr12)}, max_score_diff={dr12:.8f}")
    assert dr12 < 1e-6

    # 2. 4to5 pool & sim (full & trunc2024)
    print("  [4to5 Build] Building full + trunc2024 4to5 B6 pools with causal sim...", flush=True)
    tf_data_full = s4.load_full_tf_context(ra_full["tf_data"])
    df45_full, c_aug_45 = build_4to5_pool_and_sim(ra_full["c_assets_aug"], pq_full, "2026-12-03", allow_baostock=True, tf_dbc=tf_data_full["daily_by_code"])
    df45_tr, _ = build_4to5_pool_and_sim(ra_tr["c_assets_aug"], pq_full, "2024-12-31", allow_baostock=False)
    ep45 = ra_full["vp_v232"]["pools_by_fee"]["030"]["ep45"]
    m45 = ep45.merge(df45_full[["buy_date", "c6", "net_ret_030", "orig_score"]], left_on=["buy_date", "code6"], right_on=["buy_date", "c6"], how="left")
    diff45 = float((m45["net_ret"] - m45["net_ret_030"]).abs().max())
    sc_diff45 = float((m45["score"] - m45["orig_score"]).abs().max())
    print(f"  [4to5 Parity vs ep45(37)] matched={int(m45['net_ret_030'].notna().sum())}/37, max_ret_diff={diff45:.10f}, max_sc_diff={sc_diff45:.6f}, gate_ok={int(df45_full['gate_ok'].sum())}, pass={int(df45_full['orig_pass'].sum())}", flush=True)
    assert diff45 < 1e-5 and sc_diff45 <= 2.0 and int(df45_full["orig_pass"].sum()) >= 37
    m45_tr = df45_tr[df45_tr["buy_date"] <= "2024-12-16"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
    m45_fl = df45_full[df45_full["buy_date"] <= "2024-12-16"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
    d45_tr = float((m45_tr["net_ret_030"] - m45_fl["net_ret_030"]).abs().max())
    assert d45_tr < 1e-5, f"4to5 trunc diff {d45_tr}"
    print(f"  [4to5 Truncation <= 2024-12-16] n={len(m45_tr)}, max_diff={d45_tr:.10f} [PASS]")

    # 3. 2to3 & 3to4 V25 causal returns across ALL candidate rows (full & trunc2024)
    print("  [2to3 / 3to4 Causal Sim] Running ise.sim_trade_causal across ALL candidate rows...", flush=True)
    sim23_34 = {}
    for is_tr, ra_use, tag in [(False, ra_full, "full"), (True, ra_tr, "trunc2024")]:
        c_u = ra_use["c_assets_aug"]
        cal_set = set(c_u["cal_5y"])
        sim23_34[tag] = {}
        for sk in ("2to3", "3to4"):
            cfg, s_t1 = V232_STRAT_CFGS[sk]
            df = ra_use["c_v22"]["pools_ext"][sk].copy()
            r30_l, r80_l, ed_l, eh_l, rsn_l, m30_l, m80_l = [], [], [], [], [], [], []
            for src in df.to_dict("records"):
                s_in = dict(src)
                s_in["c6"] = str(src["code"]).zfill(6)
                s_in["score"] = float(src["orig_score"])
                s_in["score_v231"] = float(src["orig_score"])
                res30 = ise.sim_trade_causal(s_in, sk, c_u, cfg, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=s_t1)
                res80 = ise.sim_trade_causal(s_in, sk, c_u, cfg, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=s_t1)
                r30_l.append(float(res30["net_ret"])); r80_l.append(float(res80["net_ret"]))
                ed_l.append(res30["exit_date"]); eh_l.append(int(res30["exit_hhmm"])); rsn_l.append(res30["exit_reason"])
                m30_l.append(res30["mtm_pairs_json"]); m80_l.append(res80["mtm_pairs_json"])
            sim23_34[tag][sk] = pd.DataFrame({
                "buy_date": df["buy_date"].astype(str).str[:10], "c6": df["code"].astype(str).str.zfill(6),
                "v25_net_ret_030": r30_l, "v25_net_ret_080": r80_l,
                "v25_exit_date": ed_l, "v25_exit_hhmm": eh_l, "v25_exit_reason": rsn_l,
                "v25_mtm_030": m30_l, "v25_mtm_080": m80_l,
            })

    # 4. Raw Board Pools & Monte Carlo lookups
    print("  [Raw Pools & MC] Building raw board return lookups (2021-11-16..2026-12-03)...", flush=True)
    mc_raw = build_raw_board_pools_for_mc(pq_full)

    # 5. CSI300 & TF Context
    idx_raw = json.loads((SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text(encoding="utf-8"))
    csi300_map = {k: float(v) for k, v in idx_raw.get("sh000300", {}).items()}

    out = {
        "u12_full": u12_full,
        "u12_trunc": u12_tr,
        "df45_full": df45_full,
        "df45_trunc": df45_tr,
        "c_aug_45_daily": c_aug_45["daily_by_code"],
        "c_aug_45_b5m": {k: v for k, v in c_aug_45["b5m"].items() if k in set(zip(df45_full["c6"], df45_full["buy_date"])) or k[0] in set(df45_full["c6"])},
        "sim23_34": sim23_34,
        "mc_raw": mc_raw,
        "csi300_map": csi300_map,
        "tf_data_full": tf_data_full,
    }
    out_p = CACHE_DIR / "tribunal_precomp.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n[Precomp DONE in {time.time() - t0:.1f}s] Saved {out_p} ({out_p.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
