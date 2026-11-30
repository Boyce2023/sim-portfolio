#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
audit_part2_fusion_trunc_and_monday.py
Red-team empirical forensic audit (Part 2):
1) Wave 2C (18 steel aces) fusion check: which integrated vs omitted in scorecards_v2.py, parity vs wave2c_top_alt_factors.parquet.
2) Independent 2024-12-31 physical truncation verification (rebuilding day scoring on <=2024-12-31 + checking upstream leakage such as static -U list / alt_v2 / CNINFO density jump).
3) Monday 2026-11-30 full forensic audit across ALL 87 rows of monday_20261130_v2_scores.csv:
   - Check clearance of 4 old mines (江波龙 / 联讯仪器 / 芯联集成 / 国科微)
   - Deep check new candidates (扬杰科技 / 思瑞浦 / 润泽科技 / 捷捷微电 / 南大光电 / 中科仪 + full Top 10)
   - Independent raw queries against cninfo_notices_5y_pit.db (120d mode=ro), a_three_statements_pit_2015_2026.parquet (2026Q3), today_20261127_features.parquet, and raw price DB (listing age / sub-new check).
   -> Outputs v2_redteam_audit/part2_results.json and v2_redteam_audit/monday_v2_forensic_crosscheck.csv.

Zero yfinance / Zero akshare. Peak RSS < 1.8 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time, sqlite3, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = f"{ROOT}/sim-portfolio/data"
INST = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127"
W3_DIR = f"{INST}/astock_track/wave3_interactions_and_scorecards"
P2_DIR = f"{INST}/v2_upgrade/p2_exit_and_entry_floor"
P3_DIR = f"{INST}/v2_upgrade/p3_scorecards_v2"
A2_TRACK = f"{INST}/astock2_track"
A2_V2_DIR = f"{INST}/v2_upgrade/astock2_v2_track"
MON_DIR = f"{INST}/monday_ib1_20261130"
OUT_AUDIT = f"{A2_V2_DIR}/v2_redteam_audit"
os.makedirs(OUT_AUDIT, exist_ok=True)

for p in (P3_DIR, P2_DIR, W3_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _common_v2 import W2B_MMAP, W3_CACHE, W3_ALT_DIR, V2_ALT_DIR, V2_SCORE_DIR, CACHE_DIR as P3_CACHE, get_grid_meta
from scorecards_v2 import STRAT_IDS_V2, score_day_all_strategies_v2, compute_router_day_v2
from step3_run_v2_backtest_and_audit import _load_is_u_col, _open_feature_handles, _build_day_vec


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def audit_wave2c_integration(meta: dict) -> dict:
    """Verify Wave 2C 18 steel factors integration, parity vs wave2c_top_alt_factors.parquet, and pre-2021 coverage."""
    wl = json.load(open(f"{A2_TRACK}/wave2c_alt_steel/wave2c_alt_steel_whitelist.json", encoding="utf-8"))
    steel_18 = wl["wave2c_steel_factors"]

    with open(f"{P3_DIR}/scorecards_v2.py", encoding="utf-8") as f:
        sc_src = f.read()
    with open(f"{P3_DIR}/step3_run_v2_backtest_and_audit.py", encoding="utf-8") as f:
        s3_src = f.read()

    # Check which of 18 steel factors appear in scorecards_v2.py scoring logic and V2_ALT_DIR / W2B / C1
    dates = meta["dates_ev"]
    codes = meta["codes_2b"]
    c2j = {str(c): j for j, c in enumerate(codes)}
    d2t = {str(d): t for t, d in enumerate(dates)}

    # Load tail 2026-10..11 from wave2c_top_alt_factors.parquet to verify exact value parity vs alt_v2/*.npy
    w2c_cols = list(pd.read_parquet(f"{A2_TRACK}/wave2c_alt_steel/wave2c_top_alt_factors.parquet", columns=["date"]).columns)
    import pyarrow.parquet as pq
    pf_2c = pq.ParquetFile(f"{A2_TRACK}/wave2c_alt_steel/wave2c_top_alt_factors.parquet")
    schema_2c = set(pf_2c.schema_arrow.names)

    sample_dates = ["2024-09-24", "2026-11-26"]
    parity_checks = {}
    avail_in_sc = []
    omitted_steel = []
    for item in steel_18:
        fac = item["factor"]
        in_sc = (fac in sc_src)
        alt_npy = f"{V2_ALT_DIR}/{fac}.npy"
        has_alt_npy = os.path.exists(alt_npy)
        in_w2c_parq = fac in schema_2c
        if in_sc:
            avail_in_sc.append(fac)
        else:
            omitted_steel.append({"rank": item["rank"], "factor": fac, "scope": item["scope"], "oos_ic": item["oos_ic_25_26"], "role": item["scorecard_role"], "has_alt_npy": has_alt_npy})

        if has_alt_npy and in_w2c_parq:
            arr = np.load(alt_npy, mmap_mode="r")
            pre21_cov = float(np.isfinite(arr[:int(np.searchsorted(dates, "2021-01-04"))]).mean() * 100.0)
            post21_cov = float(np.isfinite(arr[int(np.searchsorted(dates, "2021-01-04")):]).mean() * 100.0)
            parity_checks[fac] = {"in_scorecards_v2": in_sc, "pre21_cov_pct": round(pre21_cov, 2), "post21_cov_pct": round(post21_cov, 2)}

    # Check value parity on 2026-11-26 for the Wave2C cols inside scorecards_v2
    chk_cols = [c for c in ["f4_xq_cnt_60d", "f5_etf_all_concept_cnt_t1", "f5_stk_minus_pri_etf_60d_t1",
                             "f1_ir_breadth_in_sw2_20d", "f1_np_accel_streak", "f6_rd049_us_vix_x_tech",
                             "f5_bj_amt_share_t1", "f5_stk_vs_20cm_leader_lag_5d"] if c in schema_2c]
    df_26 = pd.read_parquet(
        f"{A2_TRACK}/wave2c_alt_steel/wave2c_top_alt_factors.parquet",
        columns=["date", "ticker"] + chk_cols,
        filters=[("date", "==", "2026-11-26")],
    )
    df_26["c6"] = df_26["ticker"].astype(str).str.slice(0, 6)
    df_26["j"] = df_26["c6"].map(c2j).fillna(-1).astype(int)
    df_26 = df_26[df_26["j"] >= 0]
    t26 = int(d2t["2026-11-26"])
    val_parity = {}
    for col in chk_cols:
        npy_p = f"{V2_ALT_DIR}/{col}.npy"
        if not os.path.exists(npy_p):
            val_parity[col] = "MISSING_NPY_USES_ZERO_OR_OTHER_SOURCE"
            continue
        arr26 = np.load(npy_p, mmap_mode="r")[t26, df_26["j"].to_numpy()]
        pq26 = df_26[col].to_numpy(np.float32)
        both = np.isfinite(arr26) & np.isfinite(pq26)
        mad = float(np.max(np.abs(arr26[both] - pq26[both]))) if np.any(both) else -1.0
        nan_mm = int(np.sum(np.isfinite(arr26) != np.isfinite(pq26)))
        val_parity[col] = {"max_abs_diff_20261126": round(mad, 6), "nan_mismatch": nan_mm, "n_both": int(both.sum())}

    # Check which Wave2C factors referenced in scorecards_v2.py are MISSING in _open_feature_handles / alt_v2!
    for needed in ["f5_stk_minus_pri_etf_60d_t1", "f1_ir_breadth_in_sw2_20d", "f1_np_accel_streak", "f6_rd049_us_vix_x_tech", "f5_stk_vs_20cm_leader_lag_5d"]:
        if needed not in val_parity:
            val_parity[needed] = {"npy_exists": os.path.exists(f"{V2_ALT_DIR}/{needed}.npy"), "in_wave2c_parquet": needed in schema_2c}

    return {
        "steel_18_used_in_scorecards_v2": avail_in_sc,
        "steel_18_omitted_count": len(omitted_steel),
        "steel_18_omitted": omitted_steel,
        "alt_npy_coverage": parity_checks,
        "value_parity_20261126_vs_wave2c_parquet": val_parity,
    }


def audit_truncation_20241231(meta: dict) -> dict:
    """Independently run 2024-12-31 physical truncation across all 7 strategies AND check upstream/CNINFO risks."""
    dates = meta["dates_ev"]
    t_cut = int(np.searchsorted(dates, "2024-12-31"))
    assert str(dates[t_cut]) == "2024-12-31"
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))
    is_u_col = _load_is_u_col(meta["codes_2b"])
    drv = meta["reg_df"]["driver_regime"].iloc[:t_cut + 1].fillna("NON_BETA").to_numpy()
    pace = meta["reg_df"]["pace_regime"].iloc[:t_cut + 1].fillna("DEFENSIVE_FLAT").to_numpy()

    h_trunc = _open_feature_handles(meta, cutoff_t=t_cut)
    # Test 50 sampled days across 2015..2024 (including start, bear bottoms, 2024-09-24, 2024-12-01..31)
    check_dates = ["2015-06-15", "2018-10-19", "2019-03-04", "2020-07-06", "2021-07-15", "2022-04-27", "2023-05-12", "2024-02-06", "2024-09-24"]
    sample_ts = sorted(set(
        list(range(max(0, t_cut - 29), t_cut + 1))
        + [int(np.searchsorted(dates, d)) for d in check_dates]
    ))

    mmaps = {sid: np.load(f"{V2_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r") for sid in STRAT_IDS_V2 + ["Regime_Router"]}
    diffs = {sid: 0.0 for sid in STRAT_IDS_V2 + ["Regime_Router"]}
    top10_mismatches = 0
    for t in sample_ts:
        v = _build_day_vec(h_trunc, meta, is_u_col, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=False)
        cands, fulls = score_day_all_strategies_v2(v, top_k=30, use_cninfo_gates=False)
        r_cands, r_full = compute_router_day_v2(fulls, str(drv[t]), str(pace[t]), top_k=30)
        for sid in STRAT_IDS_V2:
            d = float(np.max(np.abs(fulls[sid] - mmaps[sid][t])))
            diffs[sid] = max(diffs[sid], d)
        dr = float(np.max(np.abs(r_full - mmaps["Regime_Router"][t])))
        diffs["Regime_Router"] = max(diffs["Regime_Router"], dr)
        # Also verify Top-10 index order parity on Regime_Router
        bt_row = mmaps["Regime_Router"][t]
        pos_bt = np.flatnonzero(bt_row > 0)
        if len(pos_bt) > 0:
            ord_bt = pos_bt[np.argsort(-bt_row[pos_bt], kind="mergesort")[:10]]
            if not np.array_equal(ord_bt, r_cands[0][:10]):
                top10_mismatches += 1

    # Also check CNINFO notice density jump across 2020-2026 in reg_tox / unlock20 / reduce60 / not_ctr
    i21 = int(np.searchsorted(dates, "2021-01-04"))
    i25 = int(np.searchsorted(dates, "2025-01-02"))
    cn_density = {}
    for label, s_idx, e_idx in [("15_20", 0, i21), ("IS_21_24", i21, i25), ("OOS_25_26", i25, len(dates))]:
        cn_density[label] = {
            "reg_tox_pos_rate_pct": round(float((np.nan_to_num(np.load(f"{W3_ALT_DIR}/real_reg_tox_120d.npy", mmap_mode="r")[s_idx:e_idx], nan=0) > 0).mean() * 100.0), 3),
            "reduce60_pos_rate_pct": round(float((np.nan_to_num(np.load(f"{W3_ALT_DIR}/f2_not_reduce_60d.npy", mmap_mode="r")[s_idx:e_idx], nan=0) > 0).mean() * 100.0), 3),
            "unlock20_pos_rate_pct": round(float((np.nan_to_num(np.load(f"{W3_ALT_DIR}/f2_not_unlock_20d.npy", mmap_mode="r")[s_idx:e_idx], nan=0) > 0).mean() * 100.0), 3),
        }

    return {
        "checked_days": len(sample_ts),
        "max_abs_diff_per_strategy": diffs,
        "max_abs_diff_all": max(diffs.values()),
        "top10_order_mismatches": top10_mismatches,
        "cninfo_alt_rate_by_era": cn_density,
        "caveat_static_is_u_col": "run_trunc_check slices array handles up to t_cut, but _load_is_u_col reads 2026-11-27 stock names (not PIT 2024-12-31 names)",
    }


def audit_monday_live_forensics() -> tuple[pd.DataFrame, dict]:
    """Full forensic audit of monday_20261130_v2_scores.csv against raw CNINFO DB, Q3 3-statements, today_features, and redteam CSV."""
    m2 = pd.read_csv(f"{P3_DIR}/monday_20261130_v2_scores.csv")
    m2["c6"] = m2["c6"].astype(str).str.zfill(6)
    rt_old = pd.read_csv(f"{A2_TRACK}/monday_ib1_cross_audit_20261130/astock_top10_forensic_redteam.csv")
    rt_old["c6"] = rt_old["c6"].astype(str).str.zfill(6)
    tf = pd.read_parquet(f"{MON_DIR}/today_20261127_features.parquet")
    tf["c6"] = tf["c6"].astype(str).str.zfill(6)

    # Check old 4 mines + new spotlight names across all rows of m2 + today_features
    old_mines_q = ["江波龙", "联讯仪器", "芯联集成", "国科微"]
    old_mine_status = {}
    for nm in old_mines_q:
        tf_sub = tf[tf["name"].astype(str).str.contains(nm, na=False)]
        m2_sub = m2[m2["name"].astype(str).str.contains(nm, na=False)]
        old_mine_status[nm] = {
            "in_today_features": tf_sub[["c6", "name", "is_tradable", "is_st_live"]].to_dict("records") if not tf_sub.empty else [],
            "in_monday_v2_top_lists": m2_sub[["strategy", "rank", "score_0_100", "clears_v2_floor", "redteam_badge", "auto_notes"]].to_dict("records") if not m2_sub.empty else [],
        }

    # Unique codes in m2
    uniq_codes = sorted(m2["c6"].unique().tolist())

    # 1) Query raw CNINFO SQLite (mode=ro) for ALL notices in last 120 calendar days (2026-07-30 .. 2026-11-27) AND check IPO/listing days
    conn = sqlite3.connect(f"file:{DATA_DIR}/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    ph = ",".join("?" * len(uniq_codes))
    rows_cn = conn.execute(
        f"""
        SELECT sec_code, sec_name, title, ann_type, pub_datetime_cst, trade_date_avail
        FROM notices
        WHERE sec_code IN ({ph}) AND pub_datetime_cst >= '2026-07-30'
        ORDER BY sec_code, pub_datetime_cst DESC
        """,
        uniq_codes,
    ).fetchall()
    conn.close()

    kw_groups = {
        "REDUCE": ["减持", "询价转让", "大宗交易减持"],
        "UNLOCK": ["限售", "解禁", "上市流通"],
        "RESIGN": ["辞职", "辞任", "离任", "独立董事辞", "免职"],
        "REG": ["立案", "警示函", "监管函", "监管工作函", "处罚", "通报批评", "责令改正", "行政监管措施", "问询函", "关注函", "纪律处分"],
        "FREEZE": ["冻结", "轮候冻结", "查封", "违约", "失信", "诉讼"],
        "PLEDGE": ["质押", "补充质押", "解除质押", "股份担保"],
        "DILUTION": ["向特定对象发行", "定增", "发行H股", "境外上市", "发行股份购买资产", "购买资产并募集", "募集配套资金"],
        "TERM_ABORT": ["终止发行", "终止筹划", "撤回申请文件", "终止重大资产重组"],
    }
    cn_by_code = {c: {k: [] for k in kw_groups} for c in uniq_codes}
    cn_total_cnt = {c: 0 for c in uniq_codes}
    for sc, sn, title, atype, pub_dt, td in rows_cn:
        c6 = str(sc).zfill(6)
        if c6 not in cn_by_code:
            continue
        cn_total_cnt[c6] += 1
        t_str = str(title or "")
        # Exclude purely benign boilerplate matches
        if "关于回购股份事项前十" in t_str or "使用银行承兑汇票" in t_str or "募集资金存放" in t_str or "闲置募集资金" in t_str or "专户注销" in t_str or "最近五年未被证券监管部门" in t_str:
            continue
        for grp, kws in kw_groups.items():
            if any(kw in t_str for kw in kws):
                if grp == "REG" and ("审核问询函" in t_str or "问询函回复" in t_str or "问询函中相关" in t_str):
                    continue
                if grp == "UNLOCK" and ("激励" in t_str or "归属" in t_str):
                    continue
                cn_by_code[c6][grp].append(f"{str(pub_dt)[:10]}:{t_str[:52]}")

    # 2) Query raw 2026Q3 3-statements directly from a_three_statements_pit_2015_2026.parquet
    df_3s = pd.read_parquet(
        f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet",
        columns=[
            "code", "report_date", "NOTICE_DATE", "TOTAL_OPERATE_INCOME", "OPERATE_INCOME",
            "OPERATE_COST", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE",
            "ACCOUNTS_RECE", "INVENTORY", "CONTRACT_LIAB", "gross_margin", "rev_yoy", "np_yoy", "ocf_to_ni"
        ],
        filters=[("code", "in", uniq_codes)],
    )
    df_3s["c6"] = df_3s["code"].astype(str).str.zfill(6)
    df_3s["rd"] = df_3s["report_date"].astype(str).str.slice(0, 10)
    df_3s = df_3s.sort_values(["c6", "rd", "NOTICE_DATE"]).drop_duplicates(["c6", "rd"], keep="last")

    q3_raw_map = {}
    for c6 in uniq_codes:
        sub = df_3s[df_3s["c6"] == c6].set_index("rd")
        rec = {}
        r26_q3 = sub.loc["2026-09-30"] if "2026-09-30" in sub.index else None
        r26_q2 = sub.loc["2026-06-30"] if "2026-06-30" in sub.index else None
        r25_q3 = sub.loc["2025-09-30"] if "2025-09-30" in sub.index else None
        r25_q2 = sub.loc["2025-06-30"] if "2025-06-30" in sub.index else None

        if r26_q3 is not None:
            rev9 = float(r26_q3["TOTAL_OPERATE_INCOME"] if pd.notna(r26_q3["TOTAL_OPERATE_INCOME"]) else r26_q3["OPERATE_INCOME"])
            cost9 = float(r26_q3["OPERATE_COST"]) if pd.notna(r26_q3["OPERATE_COST"]) else np.nan
            np9 = float(r26_q3["PARENT_NETPROFIT"]) if pd.notna(r26_q3["PARENT_NETPROFIT"]) else np.nan
            dnp9 = float(r26_q3["DEDUCT_PARENT_NETPROFIT"]) if pd.notna(r26_q3["DEDUCT_PARENT_NETPROFIT"]) else np.nan
            ocf9 = float(r26_q3["NETCASH_OPERATE"]) if pd.notna(r26_q3["NETCASH_OPERATE"]) else np.nan
            ar9 = float(r26_q3["ACCOUNTS_RECE"]) if pd.notna(r26_q3["ACCOUNTS_RECE"]) else np.nan
            inv9 = float(r26_q3["INVENTORY"]) if pd.notna(r26_q3["INVENTORY"]) else np.nan
            gm9 = ((rev9 - cost9) / rev9 * 100.0) if (np.isfinite(rev9) and rev9 > 0 and np.isfinite(cost9)) else float(r26_q3["gross_margin"]) if pd.notna(r26_q3["gross_margin"]) else np.nan
            rec["q3_9m_rev_yi"] = round(rev9 / 1e8, 2) if np.isfinite(rev9) else np.nan
            rec["q3_9m_np_yi"] = round(np9 / 1e8, 3) if np.isfinite(np9) else np.nan
            rec["q3_9m_dnp_yi"] = round(dnp9 / 1e8, 3) if np.isfinite(dnp9) else np.nan
            rec["q3_9m_ocf_yi"] = round(ocf9 / 1e8, 3) if np.isfinite(ocf9) else np.nan
            rec["q3_9m_ocf_to_np"] = round(ocf9 / abs(np9), 2) if (np.isfinite(ocf9) and np.isfinite(np9) and np9 > 0) else (-99.0 if (np.isfinite(ocf9) and ocf9 < 0) else np.nan)
            rec["q3_9m_rev_yoy_raw"] = round(float(r26_q3["rev_yoy"]), 2) if pd.notna(r26_q3["rev_yoy"]) else np.nan
            rec["q3_9m_np_yoy_raw"] = round(float(r26_q3["np_yoy"]), 2) if pd.notna(r26_q3["np_yoy"]) else np.nan
            rec["q3_9m_ar_to_rev"] = round(ar9 / rev9, 3) if (np.isfinite(ar9) and rev9 > 0) else np.nan
            rec["q3_9m_inv_to_rev"] = round(inv9 / rev9, 3) if (np.isfinite(inv9) and rev9 > 0) else np.nan

            if r26_q2 is not None:
                rev6 = float(r26_q2["TOTAL_OPERATE_INCOME"] if pd.notna(r26_q2["TOTAL_OPERATE_INCOME"]) else r26_q2["OPERATE_INCOME"])
                cost6 = float(r26_q2["OPERATE_COST"]) if pd.notna(r26_q2["OPERATE_COST"]) else np.nan
                dnp6 = float(r26_q2["DEDUCT_PARENT_NETPROFIT"]) if pd.notna(r26_q2["DEDUCT_PARENT_NETPROFIT"]) else np.nan
                ocf6 = float(r26_q2["NETCASH_OPERATE"]) if pd.notna(r26_q2["NETCASH_OPERATE"]) else np.nan
                q3_rev = rev9 - rev6
                q3_cost = cost9 - cost6
                q3_gm = ((q3_rev - q3_cost) / q3_rev * 100.0) if (np.isfinite(q3_rev) and q3_rev > 0 and np.isfinite(q3_cost)) else np.nan
                rec["q3_single_gm_pct"] = round(q3_gm, 2) if np.isfinite(q3_gm) else np.nan
                rec["q3_single_dnp_yi"] = round((dnp9 - dnp6) / 1e8, 3) if (np.isfinite(dnp9) and np.isfinite(dnp6)) else np.nan
                rec["q3_single_ocf_yi"] = round((ocf9 - ocf6) / 1e8, 3) if (np.isfinite(ocf9) and np.isfinite(ocf6)) else np.nan
            if r25_q3 is not None and pd.notna(r25_q3["ACCOUNTS_RECE"]):
                rec["q3_ar_yoy_pct"] = round((ar9 / float(r25_q3["ACCOUNTS_RECE"]) - 1.0) * 100.0, 1) if float(r25_q3["ACCOUNTS_RECE"]) > 0 and np.isfinite(ar9) else np.nan
        q3_raw_map[c6] = rec

    # 3) Merge today_20261127_features & raw listing date from a_daily / bj_daily
    tf_sub = tf[tf["c6"].isin(uniq_codes)].set_index("c6")
    rt_map = rt_old.set_index("c6")

    # Also merge live /tmp CNINFO feed matches shown in monday_20261130_v2_scores (where DB missed e.g. 300199/300037)
    raw_first_date = {}
    need_tickers = []
    for c6 in uniq_codes:
        if c6.startswith(("688", "689", "60")):
            need_tickers.append(f"{c6}.SH")
        elif c6.startswith(("00", "30")):
            need_tickers.append(f"{c6}.SZ")
        else:
            need_tickers.append(f"{c6}.BJ")
    for fn in ("a_daily.parquet", "bj_daily.parquet"):
        p = f"{DATA_DIR}/cn_hk_price_db/{fn}"
        d_px = pd.read_parquet(p, columns=["date", "ticker"], filters=[("ticker", "in", need_tickers)])
        d_px["c6"] = d_px["ticker"].astype(str).str.slice(0, 6)
        if not d_px.empty:
            grp = d_px.groupby("c6")["date"].agg(["min", "max", "count"])
            for c6, gr in grp.iterrows():
                raw_first_date[c6] = {"first_trade_date": str(gr["min"])[:10], "last_trade_date": str(gr["max"])[:10], "raw_trade_days": int(gr["count"])}

    # Build comprehensive row-level cross-check for every row of monday_20261130_v2_scores.csv
    out_rows = []
    for _, row in m2.iterrows():
        c6 = row["c6"]
        tf_r = tf_sub.loc[c6] if c6 in tf_sub.index else None
        q3_r = q3_raw_map.get(c6, {})
        cn_r = cn_by_code.get(c6, {})
        ld_r = raw_first_date.get(c6, {})
        rt_r = rt_map.loc[c6] if c6 in rt_map.index else None

        list_days = float(tf_r["list_days_t0"]) if (tf_r is not None and pd.notna(tf_r["list_days_t0"])) else np.nan
        hp = float(row["hold_pct_float"]) if pd.notna(row["hold_pct_float"]) else 0.0
        hp_chg = float(tf_r["hold_pct_scope_chg"]) if (tf_r is not None and pd.notna(tf_r["hold_pct_scope_chg"])) else np.nan
        is_zt = int(row["is_zt_1127"])
        peg = float(row["peg_t0"]) if pd.notna(row["peg_t0"]) else np.nan
        pe = float(row["pe_use"]) if pd.notna(row["pe_use"]) else np.nan
        ocf9_np9 = float(row["ocf9_to_np9"]) if pd.notna(row["ocf9_to_np9"]) else q3_r.get("q3_9m_ocf_to_np", np.nan)
        q3_dnp_qoq = float(row["q3_ded_np_qoq"]) if pd.notna(row["q3_ded_np_qoq"]) else np.nan
        gm_qoq = float(row["gm_q3_qoq_pp"]) if pd.notna(row["gm_q3_qoq_pp"]) else np.nan
        rev_yoy = float(row["rev_yoy"]) if pd.notna(row["rev_yoy"]) else np.nan
        kcb_lot = float(row["min_lot_yuan"])

        # Independent Red-Team Flags
        red_flags = []
        yellow_flags = []
        if is_zt == 1:
            red_flags.append("1127已涨停(次日极易一字/核按钮)")
        if hp >= 25.0:
            red_flags.append(f"公募拥挤>={hp:.1f}%")
        elif hp >= 20.0:
            yellow_flags.append(f"公募偏拥挤({hp:.1f}%)")
        if cn_r.get("REG"):
            red_flags.append(f"120d监管/问询({len(cn_r['REG'])})")
        if cn_r.get("FREEZE"):
            red_flags.append(f"120d冻结/诉讼({len(cn_r['FREEZE'])})")
        if cn_r.get("RESIGN"):
            red_flags.append(f"120d辞任({len(cn_r['RESIGN'])})")
        if cn_r.get("REDUCE"):
            # Separate 减持计划/询价转让 vs 完成
            red_or_y = [x for x in cn_r["REDUCE"] if any(k in x for k in ("计划", "询价转让", "预披露"))]
            if red_or_y:
                red_flags.append(f"120d减持/询价计划({red_or_y[0][:28]})")
            else:
                yellow_flags.append(f"120d减持记录({cn_r['REDUCE'][0][:26]})")
        if cn_r.get("UNLOCK"):
            # Check if 首发解禁 vs 激励解锁
            ipo_ul = [x for x in cn_r["UNLOCK"] if ("首发" in x or "战略配售" in x or "向特定" in x)]
            if ipo_ul:
                red_flags.append(f"120d大额解禁({ipo_ul[0][:28]})")
            else:
                yellow_flags.append(f"120d限售上市({cn_r['UNLOCK'][0][:26]})")
        if cn_r.get("PLEDGE"):
            # Check if actual 质押 vs only 解除质押
            new_pl = [x for x in cn_r["PLEDGE"] if ("解除质押" not in x or "再质押" in x or "质押公告" in x)]
            if new_pl:
                red_flags.append(f"120d质押({new_pl[0][:28]})")
        if cn_r.get("TERM_ABORT"):
            red_flags.append(f"重大资产重组/可转债终止撤回({cn_r['TERM_ABORT'][0][:28]})")
        if cn_r.get("DILUTION"):
            yellow_flags.append(f"120d定增/H股/并购配募({cn_r['DILUTION'][0][:26]})")
        elif "定增/H股稀释" in str(row.get("auto_notes", "")) or "定增/H股" in str(row.get("cninfo_90d_live_summary", "")):
            yellow_flags.append(f"step4_live定增/H股({str(row.get('cninfo_90d_live_summary', ''))[:26]})")

        if np.isfinite(list_days) and list_days < 365:
            if list_days < 180:
                red_flags.append(f"次新股(上市仅{int(list_days)}天)")
            else:
                yellow_flags.append(f"准次新股(上市{int(list_days)}天)")
        if np.isfinite(ocf9_np9) and ocf9_np9 < 0:
            if np.isfinite(q3_dnp_qoq) and q3_dnp_qoq < -30:
                red_flags.append(f"9M_OCF负({ocf9_np9:.2f})+Q3扣非崩({q3_dnp_qoq:.1f}%)")
            else:
                yellow_flags.append(f"9M_OCF负({ocf9_np9:.2f})")
        if np.isfinite(rev_yoy) and rev_yoy < -10:
            red_flags.append(f"营收大幅负增长({rev_yoy:.1f}%)")
        elif np.isfinite(rev_yoy) and rev_yoy < 0:
            yellow_flags.append(f"营收小幅负增长({rev_yoy:.1f}%)")
        if np.isfinite(q3_dnp_qoq) and q3_dnp_qoq < -50:
            red_flags.append(f"Q3单季扣非环比暴跌({q3_dnp_qoq:.1f}%)")
        if np.isfinite(gm_qoq) and gm_qoq < -3.0:
            yellow_flags.append(f"Q3毛利率环比{gm_qoq:.1f}pp")
        if np.isfinite(pe) and pe > 150:
            yellow_flags.append(f"超高PE({pe:.1f}x)")
        if np.isfinite(peg) and peg > 3.0:
            yellow_flags.append(f"高PEG({peg:.2f})")
        if str(row["board"]) == "20cm" and str(c6).startswith(("688", "689")) and kcb_lot > 50000:
            yellow_flags.append(f"科创200股高门槛({int(kcb_lot)}元)")

        indep_light = "RED" if red_flags else ("YELLOW" if yellow_flags else "GREEN")

        out_rows.append({
            "strategy": row["strategy"],
            "rank": int(row["rank"]),
            "c6": c6,
            "name": row["name"],
            "board": row["board"],
            "sw3": row["sw3"],
            "score_0_100": round(float(row["score_0_100"]), 2),
            "clears_v2_floor": int(row["clears_v2_floor"]),
            "v2_badge": row["redteam_badge"],
            "indep_redteam_light": indep_light,
            "red_flags": "; ".join(red_flags) if red_flags else "",
            "yellow_flags": "; ".join(yellow_flags) if yellow_flags else "",
            "list_days": int(list_days) if np.isfinite(list_days) else -1,
            "first_trade_date": ld_r.get("first_trade_date", ""),
            "is_zt_1127": is_zt,
            "pe_use": row["pe_use"],
            "peg_t0": row["peg_t0"],
            "g_src": row["g_src"],
            "hold_pct_float": hp,
            "rev_yoy": row["rev_yoy"],
            "q3_ded_np_qoq": row["q3_ded_np_qoq"],
            "gm_q3_qoq_pp": row["gm_q3_qoq_pp"],
            "ocf9_to_np9": row["ocf9_to_np9"],
            "q3_raw_9m_ocf_yi": q3_r.get("q3_9m_ocf_yi", np.nan),
            "q3_raw_9m_np_yi": q3_r.get("q3_9m_np_yi", np.nan),
            "q3_ar_yoy_pct": q3_r.get("q3_ar_yoy_pct", np.nan),
            "min_lot_yuan": kcb_lot,
            "cninfo_120d_total": cn_total_cnt.get(c6, 0),
            "cninfo_reduce_hits": " | ".join(cn_r.get("REDUCE", [])[:2]),
            "cninfo_unlock_hits": " | ".join(cn_r.get("UNLOCK", [])[:2]),
            "cninfo_reg_hits": " | ".join(cn_r.get("REG", [])[:2]),
            "cninfo_pledge_hits": " | ".join(cn_r.get("PLEDGE", [])[:2]),
            "cninfo_dilution_hits": " | ".join(cn_r.get("DILUTION", [])[:2]),
            "old_v1_redteam_verdict": f"{rt_r['forensic_light']} | {rt_r['verdict_headline']}" if rt_r is not None else "",
        })

    df_cross = pd.DataFrame(out_rows)
    df_cross.to_csv(f"{OUT_AUDIT}/monday_v2_forensic_crosscheck.csv", index=False, encoding="utf-8-sig")

    # Summarize pure green resonance & newly caught mines
    spot_codes = ["300373", "688536", "300442", "300623", "300346", "920186", "300672", "300199", "300661", "300037", "688766", "688385", "300620", "688099", "301396", "688017"]
    spot_df = df_cross[df_cross["c6"].isin(spot_codes)].drop_duplicates("c6")

    green_buyable = df_cross[(df_cross["clears_v2_floor"] == 1) & (df_cross["indep_redteam_light"] == "GREEN") & (df_cross["is_zt_1127"] == 0)]
    new_mines = df_cross[(df_cross["clears_v2_floor"] == 1) & (df_cross["indep_redteam_light"] == "RED")]

    summary = {
        "old_4_mines_check": old_mine_status,
        "total_rows_checked": int(len(df_cross)),
        "clearing_floor_rows": int((df_cross["clears_v2_floor"] == 1).sum()),
        "clearing_floor_RED_count": int(len(new_mines)),
        "clearing_floor_RED_unique": new_mines[["strategy", "rank", "c6", "name", "score_0_100", "v2_badge", "red_flags"]].to_dict("records"),
        "clearing_floor_PURE_GREEN": green_buyable[["strategy", "rank", "c6", "name", "board", "score_0_100", "v2_badge", "list_days", "pe_use", "peg_t0", "hold_pct_float", "min_lot_yuan"]].to_dict("records"),
        "spotlight_checks": spot_df[["c6", "name", "board", "list_days", "first_trade_date", "v2_badge", "indep_redteam_light", "red_flags", "yellow_flags", "q3_raw_9m_ocf_yi", "q3_raw_9m_np_yi", "q3_ar_yoy_pct", "cninfo_reduce_hits", "cninfo_unlock_hits", "cninfo_pledge_hits", "cninfo_dilution_hits"]].to_dict("records"),
    }
    return df_cross, summary


def main():
    t0 = time.time()
    meta = get_grid_meta()
    w2c = audit_wave2c_integration(meta)
    trunc = audit_truncation_20241231(meta)
    df_cross, mon = audit_monday_live_forensics()

    res = {
        "rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
        "wave2c_audit": w2c,
        "truncation_20241231_audit": trunc,
        "monday_live_forensics": mon,
    }
    with open(f"{OUT_AUDIT}/part2_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"[PART2 OK] rss={res['rss_mb']}MB elapsed={res['elapsed_sec']}s")
    print("W2C USED:", len(w2c["steel_18_used_in_scorecards_v2"]), w2c["steel_18_used_in_scorecards_v2"])
    print("W2C OMITTED:", w2c["steel_18_omitted_count"], [x["factor"] for x in w2c["steel_18_omitted"]])
    print("W2C PARITY:", json.dumps(w2c["value_parity_20261126_vs_wave2c_parquet"], ensure_ascii=False))
    print("TRUNC:", json.dumps(trunc, ensure_ascii=False))
    print("OLD 4 MINES:", json.dumps(mon["old_4_mines_check"], ensure_ascii=False))
    print("\n--- MONDAY PURE GREEN BUYABLE (clears_v2_floor=1 & indep GREEN) ---")
    for r in mon["clearing_floor_PURE_GREEN"]:
        print(f"  {r['strategy']:20s} #{r['rank']:2d} {r['c6']} {r['name']} ({r['board']}) sc={r['score_0_100']} badge={r['v2_badge']} ld={r['list_days']} PE={r['pe_use']} PEG={r['peg_t0']} hp={r['hold_pct_float']}%")
    print("\n--- MONDAY RED LIGHTS CLEARING FLOOR ---")
    for r in mon["clearing_floor_RED_unique"]:
        print(f"  {r['strategy']:20s} #{r['rank']:2d} {r['c6']} {r['name']} sc={r['score_0_100']} v2={r['v2_badge']} | {r['red_flags']}")


if __name__ == "__main__":
    main()
