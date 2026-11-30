#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Generate all Priority #0 Cross-Audit deliverables in astock2_track/monday_ib1_cross_audit_20261130/:
  1. astock_top10_forensic_redteam.csv
  2. astock2_monday_top15.csv
  3. astock2_monday_30cm_watch.csv
  4. cross_audit_report.json
Zero yfinance / Zero akshare. SQLite mode=ro using raw pub_datetime_cst. Peak RSS < 2.0 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import re
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
BASE_DIR = SIM / "backtests_astock/inst_beta_20261127"
IB1_DIR = BASE_DIR / "monday_ib1_20261130"
TRK_DIR = BASE_DIR / "astock2_track"
OUT_DIR = TRK_DIR / "monday_ib1_cross_audit_20261130"
sys.path.insert(0, str(OUT_DIR))

from backtest_astock2_overlay import score_astock2_surge_v1, score_ib1_v2


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def parse_live_cninfo_files() -> dict[str, dict]:
    """Parse pre-fetched 6-month live CNINFO forensic logs + 2026-11-27 live daily JSONs."""
    by_code: dict[str, list[tuple[str, str]]] = {}
    for p in (Path("/tmp/cninfo_watch20_forensic.txt"), Path("/tmp/cninfo_candidates_live.txt")):
        if not p.exists():
            continue
        cur = None
        for ln in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^===\s+(\d{6})\b", ln)
            if m:
                cur = m.group(1)
                by_code.setdefault(cur, [])
                continue
            if cur and "|" in ln and re.match(r"^\s+\d{4}-\d{2}-\d{2}", ln):
                ts, title = ln.strip().split("|", 1)
                by_code[cur].append((ts.strip()[:10], title.strip()))

    for jp in (Path("/tmp/cninfo_1127_szse.json"), Path("/tmp/cninfo_1127_sse.json")):
        if not jp.exists():
            continue
        try:
            arr = json.loads(jp.read_text(encoding="utf-8"))
            for a in arr:
                c = str(a.get("secCode", "")).zfill(6)
                t = str(a.get("announcementTitle", "")).strip()
                if c in by_code and t:
                    by_code[c].append(("2026-11-27", t))
        except Exception:
            pass
    return {c: sorted(set(v), reverse=True) for c, v in by_code.items()}


def analyze_notices(records: list[tuple[str, str]]) -> dict:
    """Deterministic notice state-machine across 90d/6m notices (checks active reduction after completion)."""
    recs_90d = [(d, t) for d, t in records if d >= "2026-08-29"]
    recs_180d = [(d, t) for d, t in records if d >= "2026-05-27"]

    # Track reduction plans vs completions by chronological order (>= handles same-day new shareholder plans like 688222)
    red_plans = sorted([d for d, t in recs_180d if re.search(r"减持.*(预披露|计划公告|拟减持)", t) and not re.search(r"终止|结果|实施情况|实施完毕|完成|回购股份集中竞价减持", t)])
    red_done = sorted([d for d, t in recs_180d if re.search(r"减持.*(完成|实施完毕|实施情况|结果|届满|终止)|自愿承诺.*不减持", t)])
    latest_plan = red_plans[-1] if red_plans else ""
    latest_done = red_done[-1] if red_done else ""
    active_red = bool(latest_plan and (not latest_done or latest_plan >= latest_done))
    completed_red = [f"{d}:{t[:28]}" for d, t in recs_90d if re.search(r"减持", t) and not re.search(r"回购", t)]

    ipo_unlock_60d = [f"{d}:{t[:32]}" for d, t in recs_180d if d >= "2026-09-28" and re.search(r"首次公开发行.*(限售|网下配售).*上市流通|首次公开发行部分限售股", t)]
    any_unlock_90d = [f"{d}:{t[:30]}" for d, t in recs_90d if re.search(r"(限售股.*上市流通|解除限售)", t)]
    real_tox = [f"{d}:{t[:30]}" for d, t in recs_180d if re.search(r"立案|行政处罚|警示函|通报批评|行政监管措施|退市风险|轮候冻结", t)]
    inquiry_6m = [f"{d}:{t[:28]}" for d, t in recs_180d if re.search(r"问询函", t)]
    resign_45d = [f"{d}:{t[:32]}" for d, t in recs_180d if d >= "2026-10-13" and re.search(r"(总经理|副总经理|财务负责人|财务总监|内审负责人).*(辞职|辞任|变更)", t)]
    resign_6m = [f"{d}:{t[:28]}" for d, t in recs_180d if re.search(r"(辞职|辞任|变更.*财务负责人)", t)]
    pledge_90d = [f"{d}:{t[:26]}" for d, t in recs_90d if re.search(r"质押", t) and not re.search(r"^关于.*解除质押的公告$", t)]
    dilution_90d = [f"{d}:{t[:28]}" for d, t in recs_180d if d >= "2026-08-19" and re.search(r"向特定对象发行|发行股份.*购买|H股|境外上市外资股", t)]
    freeze_lit_90d = [f"{d}:{t[:26]}" for d, t in recs_90d if re.search(r"轮候冻结|重大诉讼|诉讼事项", t)]

    flags = []
    if active_red:
        flags.append(f"减持计划期({latest_plan})")
    elif completed_red:
        flags.append(f"近90d有已完减持({completed_red[0][:10]})")
    if ipo_unlock_60d:
        flags.append(f"近60d首发解禁({ipo_unlock_60d[0][:10]})")
    elif any_unlock_90d:
        flags.append(f"近90d解禁({any_unlock_90d[0][:10]})")
    if real_tox:
        flags.append(f"监管/冻结重雷({real_tox[0][:24]})")
    if resign_45d:
        flags.append(f"45d关键高管变动({resign_45d[0][:24]})")
    elif resign_6m:
        flags.append(f"6m高管变动({resign_6m[0][:10]})")
    if pledge_90d:
        flags.append(f"90d质押({pledge_90d[0][:10]})")
    if dilution_90d:
        flags.append(f"定增/H股稀释({dilution_90d[0][:10]})")
    if freeze_lit_90d and not real_tox:
        flags.append(f"诉讼({freeze_lit_90d[0][:18]})")
    if inquiry_6m:
        flags.append(f"问询回复({inquiry_6m[0][:10]})")

    return {
        "active_red": int(active_red),
        "ipo_unlock_60d": int(len(ipo_unlock_60d) > 0),
        "real_tox": int(len(real_tox) > 0),
        "resign_45d": int(len(resign_45d) > 0),
        "has_pledge_90d": int(len(pledge_90d) > 0),
        "has_dilution_90d": int(len(dilution_90d) > 0),
        "summary": "; ".join(flags) if flags else "近90日零减持/解禁/质押(近6月零监管/高管雷)",
    }


def load_three_stmt_features(codes: list[str]) -> pd.DataFrame:
    """Compute single-quarter Q1/Q2/Q3 rev/deduct_np/GM, 9M OCF/NP, and BS growth YoY."""
    st = pd.read_parquet(SIM / "data/a_three_statements_pit_2015_2026.parquet")
    st["c6"] = st["code"].astype(str).str[-6:]
    st = (
        st[st["c6"].isin(codes) & (st["report_date"] >= "2025-03-31")]
        .sort_values(["c6", "report_date", "NOTICE_DATE"])
        .drop_duplicates(["c6", "report_date"], keep="last")
    )
    rows = []
    for c in codes:
        s = st[st["c6"] == c].set_index("report_date")

        def g(rd: str, col: str) -> float:
            return float(s.loc[rd, col]) if (rd in s.index and pd.notna(s.loc[rd, col])) else np.nan

        r25_6 = g("2025-06-30", "TOTAL_OPERATE_INCOME")
        r25_9 = g("2025-09-30", "TOTAL_OPERATE_INCOME")
        r1 = g("2026-03-31", "TOTAL_OPERATE_INCOME")
        r2 = g("2026-06-30", "TOTAL_OPERATE_INCOME") - r1
        r3 = g("2026-09-30", "TOTAL_OPERATE_INCOME") - g("2026-06-30", "TOTAL_OPERATE_INCOME")
        q3_rev_yy = ((r3 / (r25_9 - r25_6)) - 1.0) * 100.0 if pd.notna(r25_9) and pd.notna(r25_6) and (r25_9 - r25_6) > 0 else np.nan
        q3_rev_qq = ((r3 / r2) - 1.0) * 100.0 if pd.notna(r2) and r2 > 0 and pd.notna(r3) else np.nan

        d1 = g("2026-03-31", "DEDUCT_PARENT_NETPROFIT")
        d2 = g("2026-06-30", "DEDUCT_PARENT_NETPROFIT") - d1
        d3 = g("2026-09-30", "DEDUCT_PARENT_NETPROFIT") - g("2026-06-30", "DEDUCT_PARENT_NETPROFIT")
        d3_qq = ((d3 / abs(d2)) - 1.0) * 100.0 if pd.notna(d2) and abs(d2) > 1e5 and pd.notna(d3) else np.nan

        oc2 = g("2026-06-30", "OPERATE_COST") - g("2026-03-31", "OPERATE_COST")
        oc3 = g("2026-09-30", "OPERATE_COST") - g("2026-06-30", "OPERATE_COST")
        op2 = g("2026-06-30", "OPERATE_INCOME") - g("2026-03-31", "OPERATE_INCOME")
        op3 = g("2026-09-30", "OPERATE_INCOME") - g("2026-06-30", "OPERATE_INCOME")
        gm2 = (1.0 - oc2 / op2) * 100.0 if pd.notna(op2) and op2 > 0 and pd.notna(oc2) else np.nan
        gm3 = (1.0 - oc3 / op3) * 100.0 if pd.notna(op3) and op3 > 0 and pd.notna(oc3) else np.nan
        gm_qq = gm3 - gm2 if pd.notna(gm3) and pd.notna(gm2) else np.nan

        ocf9 = g("2026-09-30", "NETCASH_OPERATE")
        np9 = g("2026-09-30", "PARENT_NETPROFIT")
        ocf9_np = ocf9 / np9 if pd.notna(ocf9) and pd.notna(np9) and abs(np9) > 1e5 else np.nan

        inv25, inv26 = g("2025-09-30", "INVENTORY"), g("2026-09-30", "INVENTORY")
        ar25, ar26 = g("2025-09-30", "ACCOUNTS_RECE"), g("2026-09-30", "ACCOUNTS_RECE")
        cip25, cip26 = g("2025-09-30", "CIP"), g("2026-09-30", "CIP")
        inv_yy = (inv26 / inv25 - 1.0) * 100.0 if pd.notna(inv25) and inv25 > 0 and pd.notna(inv26) else np.nan
        ar_yy = (ar26 / ar25 - 1.0) * 100.0 if pd.notna(ar25) and ar25 > 0 and pd.notna(ar26) else np.nan
        cip_yy = (cip26 / cip25 - 1.0) * 100.0 if pd.notna(cip25) and cip25 > 0 and pd.notna(cip26) else np.nan

        rows.append({
            "c6": c,
            "q1_rev_yi": round(r1 / 1e8, 2) if pd.notna(r1) else np.nan,
            "q2_rev_yi": round(r2 / 1e8, 2) if pd.notna(r2) else np.nan,
            "q3_rev_yi": round(r3 / 1e8, 2) if pd.notna(r3) else np.nan,
            "q3_rev_yoy_pct": round(q3_rev_yy, 1) if pd.notna(q3_rev_yy) else np.nan,
            "q3_rev_qoq_pct": round(q3_rev_qq, 1) if pd.notna(q3_rev_qq) else np.nan,
            "q1_ded_np_yi": round(d1 / 1e8, 2) if pd.notna(d1) else np.nan,
            "q2_ded_np_yi": round(d2 / 1e8, 2) if pd.notna(d2) else np.nan,
            "q3_ded_np_yi": round(d3 / 1e8, 2) if pd.notna(d3) else np.nan,
            "q3_ded_np_qoq_pct": round(d3_qq, 1) if pd.notna(d3_qq) else np.nan,
            "gm_q2_pct": round(gm2, 1) if pd.notna(gm2) else np.nan,
            "gm_q3_pct": round(gm3, 1) if pd.notna(gm3) else np.nan,
            "gm_q3_qoq_pp": round(gm_qq, 1) if pd.notna(gm_qq) else np.nan,
            "ocf_9m_yi": round(ocf9 / 1e8, 2) if pd.notna(ocf9) else np.nan,
            "ocf9_to_np9": round(ocf9_np, 2) if pd.notna(ocf9_np) else np.nan,
            "inv_yoy_pct": round(inv_yy, 1) if pd.notna(inv_yy) else np.nan,
            "ar_yoy_pct": round(ar_yy, 1) if pd.notna(ar_yy) else np.nan,
            "cip_yoy_pct": round(cip_yy, 1) if pd.notna(cip_yy) else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    print("[CROSS-AUDIT] Loading features, 1C/2B slices, valuation, margin, org_basicinfo ...")
    f = pd.read_parquet(IB1_DIR / "today_20261127_features.parquet")
    f["g_np_use"] = np.where(f["deduct_np_yoy"].notna(), f["deduct_np_yoy"], f["np_yoy"]).astype(np.float32)

    f1c = pd.read_parquet(TRK_DIR / "inst_fund_us_factors_2015_2026_pit.parquet", filters=[("dt", "==", "2026-11-26")])
    f2b = pd.read_parquet(TRK_DIR / "inst_alt_factors_500_pit.parquet", filters=[("dt", "==", "2026-11-26")])
    drop_ov = {"dt", "is_bj", "is_20cm", "is_cyb", "is_kcb", "mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"}
    m = f.merge(f1c[[c for c in f1c.columns if c not in drop_ov]], on="c6", how="left")
    m = m.merge(f2b[[c for c in f2b.columns if c not in drop_ov]], on="c6", how="left")

    val = pd.read_parquet(SIM / "data/a_valuation_isst_pit_2015_2026.parquet", columns=["date", "code", "peTTM", "pbMRQ", "psTTM"], filters=[("date", "==", "2026-11-26")])
    val["c6"] = val["code"].astype(str).str[-6:]
    m = m.merge(val[["c6", "peTTM", "pbMRQ", "psTTM"]], on="c6", how="left")
    m["ps_live"] = m["psTTM"] * (1.0 + m["ret_t0"].fillna(0.0))
    m["pb_live"] = m["pbMRQ"] * (1.0 + m["ret_t0"].fillna(0.0))

    rev_rank = m["f1_rev_q_yoy"].fillna(m["rev_yoy"]).rank(pct=True)
    ps_rank = m["ps_live"].rank(pct=True)
    m["sciss_live"] = (0.5 + 0.5 * (rev_rank - ps_rank)).clip(0, 1)
    m["us_lag_live"] = m["f5_us_chain_ret_20d"] - (m["ret_20d_pre"].fillna(0.0) + m["ret_t0"].fillna(0.0))

    m["mcap_yi_t0"] = m["float_mv_yi"]
    m["amt_t0_yi"] = m["amount_yi"]
    m["f3_rev_vs_ps_scissor_a03"] = m["sciss_live"].fillna(m["f3_rev_vs_ps_scissor_a03"])
    m["f5_us_lag_scissor_20d"] = m["us_lag_live"].fillna(m["f5_us_lag_scissor_20d"])

    org = pd.read_parquet(BASE_DIR / "data_patches/_cache_org_basicinfo.parquet", columns=["SECURITY_CODE", "LISTING_DATE"])
    org["c6"] = org["SECURITY_CODE"].astype(str).str.zfill(6)
    org["list_date"] = org["LISTING_DATE"].astype(str).str[:10]
    m = m.merge(org[["c6", "list_date"]].drop_duplicates("c6"), on="c6", how="left")

    # Compute ib1_v2 and astock2_surge_v1 across full 5,928 stocks
    m["ib1_v2_score"] = score_ib1_v2(m)
    m["a2_surge_score"] = score_astock2_surge_v1(m)
    m["res_blend_score"] = 0.5 * m["ib1_v2_score"] + 0.5 * m["a2_surge_score"]

    # Load SQLite 90d notices for all stocks (`mode=ro`, `pub_datetime_cst`)
    conn_n = sqlite3.connect(f"file:{SIM}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    not_90 = pd.read_sql_query("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst >= '2026-05-27'", conn_n)
    conn_n.close()

    live_cninfo = parse_live_cninfo_files()
    db_map: dict[str, list[tuple[str, str]]] = {}
    for c6, grp in not_90.groupby("sec_code"):
        db_map[c6] = list(zip(grp["pub_datetime_cst"].str[:10], grp["title"]))

    # Top10 astock + Top60 candidate codes for 3-stmt, margin, IR, notice state machine
    ib1_top10 = pd.read_csv(IB1_DIR / "monday_20261130_top10_candidates.csv", dtype={"c6": str})
    ib1_top10["c6"] = ib1_top10["c6"].str.zfill(6)
    ib1_rank_map = {r["c6"]: i + 1 for i, r in ib1_top10.iterrows()}

    # Pre-filter broad eligible pool (~80 stocks) + all Top10 + top BSE to compute 3-stmt & margin fast
    cand_pool = m[
        ((m["is_bj"] == 0) & (m["is_st"] == 0) & (m["is_st_live"] == 0) & (m["is_tradable"] == 1)
         & (m["list_days_t0"] >= 120) & (m["float_mv_yi"] >= 100.0) & (m["amount_yi"] >= 5.0)
         & (m["ret_t0"] >= 0.03) & (m["vol_spike_t0"].fillna(1.3) < 2.50)
         & (m["rev_yoy"].fillna(-999) >= 15.0) & (m["g_np_use"].fillna(-999) >= 15.0))
        | (m["c6"].isin(ib1_top10["c6"]))
        | ((m["is_bj"] == 1) & (m["amount_yi"] >= 1.0) & (m["float_mv_yi"] >= 20.0))
    ]["c6"].unique().tolist()

    print(f"[CROSS-AUDIT] Computing 3-stmt, margin, IR & notice state machine for {len(cand_pool)} focus stocks ...")
    st_df = load_three_stmt_features(cand_pool)
    m = m.merge(st_df, on="c6", how="left")

    # Margin 60td & 20td
    mg = pd.read_parquet(SIM / "data/a_margin_pit_2015_2026.parquet", columns=["date", "code", "rzye", "rzyezb"])
    mg["c6"] = mg["code"].astype(str).str[-6:]
    mg = mg[mg["c6"].isin(cand_pool) & (mg["date"] >= "2026-08-01")].sort_values(["c6", "date"])
    mg_rows = []
    for c6, g in mg.groupby("c6"):
        if len(g) >= 2:
            last = g.iloc[-1]
            r60 = g.iloc[-61] if len(g) >= 61 else g.iloc[0]
            r20 = g.iloc[-21] if len(g) >= 21 else g.iloc[0]
            mg_rows.append({
                "c6": c6,
                "margin_bal_yi": round(float(last["rzye"]) / 1e8, 2),
                "margin_ratio_pct": round(float(last["rzyezb"]), 2),
                "margin_60td_chg_pct": round((float(last["rzye"]) / float(r60["rzye"]) - 1.0) * 100.0, 1) if r60["rzye"] > 0 else np.nan,
                "margin_20td_chg_pct": round((float(last["rzye"]) / float(r20["rzye"]) - 1.0) * 100.0, 1) if r20["rzye"] > 0 else np.nan,
            })
    m = m.merge(pd.DataFrame(mg_rows), on="c6", how="left")

    # IR QA 60d/120d + keyword extraction
    conn_ir = sqlite3.connect(f"file:{SIM}/data/cninfo_ir_qa_5y_pit.db?mode=ro", uri=True)
    ph = ",".join(["?"] * len(cand_pool))
    ir_df = pd.read_sql_query(f"SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa WHERE pub_datetime_cst >= '2026-07-30' AND sec_code IN ({ph})", conn_ir, params=cand_pool)
    conn_ir.close()
    ir_kws = ["光模块", "CPO", "算力", "AI", "存储", "涨价", "满产", "扩产", "出海", "PCB", "半导体", "国产替代", "订单", "毛利率", "汽车"]
    ir_rows = []
    for c6, g in ir_df.groupby("sec_code"):
        txt = " ".join(g["full_text"].fillna("").astype(str).tolist())
        hits = [kw for kw in ir_kws if kw in txt]
        ir_rows.append({
            "c6": c6,
            "ir_cnt_120d_db": int(len(g)),
            "ir_cnt_60d_db": int((g["pub_datetime_cst"] >= "2026-09-28").sum()),
            "ir_keywords_120d": ",".join(hits[:5]) if hits else "常规交流",
        })
    if ir_rows:
        m = m.merge(pd.DataFrame(ir_rows), on="c6", how="left")
    else:
        m["ir_cnt_120d_db"] = 0
        m["ir_cnt_60d_db"] = 0
        m["ir_keywords_120d"] = ""
    m["ir_cnt_120d_db"] = m["ir_cnt_120d_db"].fillna(0).astype(int)
    m["ir_cnt_60d_db"] = m["ir_cnt_60d_db"].fillna(0).astype(int)
    m["ir_keywords_120d"] = m["ir_keywords_120d"].fillna("无")

    # Notice state machine combining DB + Live CNINFO HTTP
    not_rows = []
    for c6 in cand_pool:
        merged_recs = sorted(set(db_map.get(c6, []) + live_cninfo.get(c6, [])), reverse=True)
        res = analyze_notices(merged_recs)
        res["c6"] = c6
        res["live_cninfo_verified"] = int(c6 in live_cninfo)
        not_rows.append(res)
    not_summary_df = pd.DataFrame(not_rows).rename(columns={"summary": "cninfo_90d_live_summary"})
    m = m.merge(not_summary_df, on="c6", how="left")

    # Save helper columns
    m["sweet_open_low"] = (m["close"] * 0.98).round(2)
    m["sweet_open_high"] = (m["close"] * 1.04).round(2)
    m["abort_open_px"] = (m["close"] * 1.06).round(2)
    m["float_pct_of_total"] = (m["float_mv_yi"] / m["total_mv_yi"].replace(0, np.nan) * 100.0).round(1)

    # =========================================================================
    # DELIVERABLE 1: astock_top10_forensic_redteam.csv
    # =========================================================================
    verdicts_top10 = {
        "300620": ("YELLOW", "高估值负现金流+并购稀释但主线共振", "Q3营收+106.4%且10-29机构LHB净买1.57亿,但PE 142.3x/PS 21.4x,9M OCF -1.30亿(OCF/NP -0.45),AR+79%/存货+69%,发行股份+可转债并购配募稀释;仅限[-2%,+4%]低吸"),
        "300373": ("GREEN", "一号席最强绿灯共振核心", "2014年上市成熟期,6个月零减持/解禁/监管/质押雷;Q3单季营收+40.9%/扣非+41.2% QoQ,毛利率升至37.4%(+2.7pp),OCF/NP 0.70(TTM 1.04),PE 24.4x/PEG 0.64,34只公募(2.7%)低拥挤"),
        "301536": ("YELLOW", "高增速低PEG但存货暴增+财务/内审辞职", "Q3营收+151.2%/扣非+38.8% QoQ/PE 22.6x,但存货暴增+323.9%且9M OCF/NP仅0.27(Q3单季OCF骤降至0.52亿),10-27变更财务负责人+内审辞职,港股听证稀释+55.5%筹码2027-03解禁"),
        "688808": ("RED", "次新刚解禁+极度拥挤+单日天量透支", "2026-04-24上市仅146日(80%未流通),10-17刚经历IPO网下限售上市流通;589只公募抱团占流通盘34.80%极度拥挤;740元高价+年内高点回撤60.6%+单日+18.21%换手20%(45.1亿)极易高开核按钮"),
        "301308": ("RED", "4重硬伤叠加(最强否决)", "11-25(两日前)副总兼财务负责人双双辞任;Q3单季扣非环比暴跌-31.8%/毛利率骤降-16.6pp(61.3%->44.7%)确认周期见顶;9M OCF -22.74亿(OCF/NP -0.16)配284.6亿存货(+234%);融资占比8.23%+年内回撤72%+A/H增发稀释"),
        "688519": ("YELLOW", "Q3业绩大拐点但现金流负+多重稀释", "Q3毛利率+16.4pp QoQ至38.1%/扣非+223% QoQ/PE 25.8x,但9M OCF -1.00亿(-0.07x)/AR翻倍/存货+162.9%,已注册定增+拟H股+回购减持余波,60日融资余额+18.9%,且+17.29%近涨停防高开"),
        "300811": ("GREEN", "次强绿灯共振(零风险公告+高增速)", "2019年上市,6个月零减持/监管/辞职雷(主动回购注销);Q3营收+101.7%/扣非+39.5% QoQ,毛利率41.4%(+1.8pp QoQ),OCF/NP 0.65,33只公募(3.9%)低拥挤(唯一留意7月H股申请与PE 44.3x)"),
        "688469": ("RED", "密集IPO解禁+高PE+低扣非纯度", "10-31及11-20连续两次首发限售/期权行权解禁,PE高达107.2x,9M扣非纯度低(-0.33),盈利体量难支撑市值与持续解禁抛压"),
        "688385": ("YELLOW", "增速放缓+非经常损益波动+大宗减持阴影", "Q3扣非+33.5% QoQ且毛利率63.3%,但Q3营收同比仅+12.9%放缓,Q3归母受Q2一次性收益退坡环比-69.8%,10-29现5%以上股东询价转让"),
        "300672": ("RED", "20%涨停高溢价+超高PE与融资杠杆", "11-27 20%一字涨停次日高开核按钮风险极高;PE 138.7x/PS 8.5x,合同负债-81.5%,Q3毛利率-3.5pp QoQ(43.1%),融资占比8.89%居Top10最高且9月股东质押"),
    }

    t10_df = m[m["c6"].isin(ib1_top10["c6"])].copy()
    t10_df["ib1_rank"] = t10_df["c6"].map(ib1_rank_map)
    t10_df = t10_df.sort_values("ib1_rank")
    t10_df["forensic_light"] = t10_df["c6"].map(lambda x: verdicts_top10[x][0])
    t10_df["verdict_headline"] = t10_df["c6"].map(lambda x: verdicts_top10[x][1])
    t10_df["forensic_evidence"] = t10_df["c6"].map(lambda x: verdicts_top10[x][2])

    cols_t10 = [
        "ib1_rank", "c6", "name", "sw3", "forensic_light", "verdict_headline", "forensic_evidence",
        "ib1_v2_score", "a2_surge_score", "res_blend_score",
        "close", "pct_chg", "is_zt_t0", "float_mv_yi", "total_mv_yi", "float_pct_of_total",
        "amount_yi", "vol_spike_t0", "turnover", "list_date", "list_days_t0", "c_ma20_t0", "c_ma60_t0", "dist_hi250_t0",
        "rev_yoy", "q3_rev_yoy_pct", "deduct_np_yoy", "q1_ded_np_yi", "q2_ded_np_yi", "q3_ded_np_yi", "q3_ded_np_qoq_pct",
        "gm_q2_pct", "gm_q3_pct", "gm_q3_qoq_pp", "ocf_9m_yi", "ocf9_to_np9", "f2_ocf_ttm_to_np_ttm",
        "inv_yoy_pct", "ar_yoy_pct", "contract_liab_yoy", "cip_yoy_pct",
        "pe_use", "pb_live", "ps_live", "peg_t0", "sciss_live", "us_lag_live",
        "fund_cnt", "hold_pct_float", "hold_pct_yoy", "ir_cnt_60d_db", "ir_cnt_120d_db", "ir_keywords_120d",
        "lhb_inst_net_60d_yi", "margin_bal_yi", "margin_ratio_pct", "margin_60td_chg_pct",
        "cninfo_90d_live_summary", "sweet_open_low", "sweet_open_high", "abort_open_px",
    ]
    t10_df[cols_t10].round(3).to_csv(OUT_DIR / "astock_top10_forensic_redteam.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # DELIVERABLE 2: astock2_monday_top15.csv (10cm/20cm clean full-market Top 15)
    # =========================================================================
    clean_mask = (
        (m["is_bj"] == 0)
        & (m["is_st"] == 0)
        & (m["is_st_live"] == 0)
        & (m["is_tradable"] == 1)
        & (m["list_days_t0"] >= 120)
        & (m["float_mv_yi"] >= 100.0)
        & (m["amount_yi"] >= 5.0)
        & (m["ret_t0"] >= 0.03)
        & (m["vol_spike_t0"].fillna(1.3) < 2.50)
        & (m["rev_yoy"].fillna(-999.0) >= 15.0)
        & (m["g_np_use"].fillna(-999.0) >= 15.0)
        # Forensic hard gates
        & (m["active_red"].fillna(0) == 0)
        & (m["ipo_unlock_60d"].fillna(0) == 0)
        & (m["real_tox"].fillna(0) == 0)
        & (m["resign_45d"].fillna(0) == 0)
        & (m["q3_ded_np_qoq_pct"].fillna(0.0) > -30.0)
        & (m["gm_q3_qoq_pp"].fillna(0.0) > -4.0)
        & (m["hold_pct_float"].fillna(0.0) < 25.0)
        & (m["lhb_inst_net_60d_yi"].fillna(0.0) > -3.0)
        & ~((m["pe_use"].fillna(0.0) > 120.0) & (m["ocf9_to_np9"].fillna(1.0) < 0.0))
        & (m["pe_use"].fillna(0.0) <= 250.0)
        & ~((m["margin_ratio_pct"].fillna(0.0) >= 8.5) & (m["pe_use"].fillna(0.0) > 100.0))
    )
    elig_clean = m[clean_mask].sort_values(["a2_surge_score", "amount_yi"], ascending=[False, False]).copy()
    top15 = elig_clean.head(15).copy().reset_index(drop=True)
    top15["a2_rank"] = np.arange(1, len(top15) + 1)
    top15["board"] = np.where(top15["is_20cm"] == 1, "20cm", "10cm")
    top15["astock_top10_rank"] = top15["c6"].map(ib1_rank_map).fillna(0).astype(int)
    top15["resonance_tag"] = np.where(
        top15["astock_top10_rank"] > 0,
        "双席绿/黄共振(#" + top15["astock_top10_rank"].astype(str) + ")",
        "astock2独立新增",
    )
    # Assign clean Green/Yellow operational note (ZT or PE>100 or pledge/dilution gets Yellow caution)
    def tag_top15_light(r) -> str:
        if r["c6"] in verdicts_top10:
            return verdicts_top10[r["c6"]][0]
        caution = []
        if r["is_zt_t0"] == 1:
            caution.append("前日涨停防高开")
        if pd.notna(r["pe_use"]) and r["pe_use"] > 100:
            caution.append(f"高估值PE={r['pe_use']:.0f}x")
        if pd.notna(r["margin_ratio_pct"]) and r["margin_ratio_pct"] >= 8.5:
            caution.append(f"高融资{r['margin_ratio_pct']:.1f}%")
        if r["has_dilution_90d"] == 1 or r["has_pledge_90d"] == 1:
            caution.append("含融资稀释/质押记录")
        if pd.notna(r["ocf9_to_np9"]) and r["ocf9_to_np9"] < 0:
            caution.append("9M OCF为负")
        return "YELLOW" if caution else "GREEN"

    top15["forensic_light"] = top15.apply(tag_top15_light, axis=1)

    cols_t15 = [
        "a2_rank", "c6", "name", "board", "sw1", "sw2", "sw3", "resonance_tag", "astock_top10_rank", "forensic_light",
        "a2_surge_score", "ib1_v2_score", "res_blend_score",
        "close", "pct_chg", "is_zt_t0", "float_mv_yi", "total_mv_yi", "amount_yi", "vol_spike_t0", "turnover",
        "list_date", "list_days_t0", "c_ma20_t0", "c_ma60_t0", "dist_hi250_t0",
        "rev_yoy", "q3_rev_yoy_pct", "deduct_np_yoy", "q1_ded_np_yi", "q2_ded_np_yi", "q3_ded_np_yi", "q3_ded_np_qoq_pct",
        "gm_q2_pct", "gm_q3_pct", "gm_q3_qoq_pp", "ocf_9m_yi", "ocf9_to_np9", "f2_ocf_ttm_to_np_ttm",
        "inv_yoy_pct", "ar_yoy_pct", "contract_liab_yoy",
        "pe_use", "pb_live", "ps_live", "peg_t0", "sciss_live", "us_lag_live",
        "fund_cnt", "hold_pct_float", "hold_pct_yoy", "ir_cnt_60d_db", "ir_cnt_120d_db", "ir_keywords_120d",
        "lhb_inst_net_60d_yi", "margin_ratio_pct", "margin_60td_chg_pct",
        "cninfo_90d_live_summary", "sweet_open_low", "sweet_open_high", "abort_open_px",
    ]
    top15[cols_t15].round(3).to_csv(OUT_DIR / "astock2_monday_top15.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # DELIVERABLE 3: astock2_monday_30cm_watch.csv (BSE 30cm separate appendix)
    # =========================================================================
    bj_pool = m[
        (m["is_bj"] == 1) & (m["is_st"] == 0) & (m["is_tradable"] == 1)
        & (m["amount_yi"] >= 1.0) & (m["float_mv_yi"] >= 20.0) & (m["ret_t0"] >= 0.05)
        & (m["real_tox"].fillna(0) == 0) & (m["list_days_t0"] >= 180)
        & (m["q3_ded_np_qoq_pct"].fillna(0.0) > -30.0)
    ].sort_values(["amount_yi", "a2_surge_score"], ascending=[False, False]).head(5).copy().reset_index(drop=True)
    bj_pool["bj_rank"] = np.arange(1, len(bj_pool) + 1)
    bj_pool["board"] = "30cm_BSE"
    bj_pool["forensic_light"] = np.where(bj_pool["c6"] == "920045", "YELLOW", "YELLOW/WATCH")
    cols_bj = [
        "bj_rank", "c6", "name", "board", "sw3", "forensic_light", "a2_surge_score",
        "close", "pct_chg", "float_mv_yi", "total_mv_yi", "amount_yi", "vol_spike_t0",
        "list_date", "list_days_t0", "c_ma60_t0", "rev_yoy", "deduct_np_yoy", "q3_ded_np_qoq_pct",
        "gm_q3_pct", "ocf9_to_np9", "pe_use", "fund_cnt", "hold_pct_float",
        "lhb_inst_net_60d_yi", "cninfo_90d_live_summary", "sweet_open_low", "sweet_open_high",
    ]
    bj_pool[cols_bj].round(3).to_csv(OUT_DIR / "astock2_monday_30cm_watch.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # DELIVERABLE 4: cross_audit_report.json
    # =========================================================================
    hist_audit = json.loads((OUT_DIR / "historical_incremental_audit.json").read_text(encoding="utf-8"))
    # Capture vetted exclusions from raw ib1 top20 / astock2 pool for audit trail
    veto_watch = ["300821", "300903", "688110", "301536", "688808", "301308", "300209", "000636", "688025", "688146", "300814", "300489", "300672", "300620", "688222", "688469", "920593", "920438"]
    veto_log = []
    for c6 in veto_watch:
        r = m[m["c6"] == c6]
        if r.empty:
            continue
        r = r.iloc[0]
        veto_log.append({
            "c6": c6, "name": str(r["name"]), "ib1_rank": int(ib1_rank_map.get(c6, 0)),
            "pct_chg": round(float(r["pct_chg"]), 2),
            "q3_ded_np_qoq_pct": float(r["q3_ded_np_qoq_pct"]) if pd.notna(r["q3_ded_np_qoq_pct"]) else None,
            "gm_q3_qoq_pp": float(r["gm_q3_qoq_pp"]) if pd.notna(r["gm_q3_qoq_pp"]) else None,
            "ocf9_to_np9": float(r["ocf9_to_np9"]) if pd.notna(r["ocf9_to_np9"]) else None,
            "pe_use": round(float(r["pe_use"]), 1) if pd.notna(r["pe_use"]) else None,
            "hold_pct_float": round(float(r["hold_pct_float"]), 2) if pd.notna(r["hold_pct_float"]) else None,
            "cninfo_summary": str(r["cninfo_90d_live_summary"]),
        })

    cross_report = {
        "audit_timestamp_cst": pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M:%S"),
        "universe_checked": int(len(m)),
        "clean_pool_count": int(len(elig_clean)),
        "astock_pipeline_blindspots_found": [
            "step5 fetch_recent_notices only scanned >=2026-10-15 (43d, not 90d) and omitted keywords 限售/解禁/上市流通/辞职/辞任/变更财务负责人/行政监管措施/轮候冻结.",
            "step5 relied on 9M cumulative YTD growth only, missing Q3 single-quarter QoQ collapse (301308 -31.8%, 300821 -48.7%) and GM cliff (301308 -16.6pp QoQ).",
            "Local cninfo_notices_5y_pit.db missed 688808 2026-10-17 IPO offline-placement unlock, while live CNINFO HTTP caught 688110 10-31 regulatory decision, 301308 11-25 dual CFO/VP resignation, 920593 11-25 CSRC investigation.",
            "a_fund_holdings_pit Q2 is semi-annual full disclosure (400-900 funds) while Q3 is Top-10 only; Q3 overcrowding must use fund_cnt_yoy / hold_pct_float (688808 at 34.80% / 589 funds).",
        ],
        "historical_empirical_summary": hist_audit,
        "astock_top10_verdicts": t10_df[["ib1_rank", "c6", "name", "forensic_light", "verdict_headline", "forensic_evidence", "sweet_open_low", "sweet_open_high", "abort_open_px"]].to_dict(orient="records"),
        "astock2_top15_summary": top15[["a2_rank", "c6", "name", "sw3", "resonance_tag", "forensic_light", "a2_surge_score", "close", "pct_chg", "pe_use", "ocf9_to_np9", "sweet_open_low", "sweet_open_high", "abort_open_px"]].to_dict(orient="records"),
        "astock2_30cm_watch": bj_pool[["bj_rank", "c6", "name", "sw3", "forensic_light", "close", "pct_chg", "float_mv_yi", "amount_yi", "pe_use", "cninfo_90d_live_summary"]].to_dict(orient="records"),
        "forensic_veto_audit_trail": veto_log,
        "monday_0925_execution_guardrails": {
            "sweet_gap_zone": "[-2.0%, +4.0%] at 09:25 auction (20cm hard floor -3.0%)",
            "hard_abort_zone": ">= +5.0% caution / > +6.0% absolute abort (historical non-ZT T0 stocks >+6% on GroupB_5Y yielded 20d=-10.60%, win=26.0%; GroupA_5Y 20d=-8.43%, win=4.8%)",
            "resonance_core_picks": ["300373 扬杰科技 (GREEN)", "300811 铂科新材 (GREEN)"],
            "astock2_high_conviction_additions": ["300623 捷捷微电", "688766 普冉股份 (replaces 301308)", "300661 圣邦股份", "300223 君正股份", "300548 长芯博创"],
            "conditional_yellow_tactical": ["300620 光库科技 ([-2%,+3%] only)", "688519 南亚新材 ([-2%,+3%] only)", "301536 星宸科技 ([-1%,+3%] small size)"],
            "red_vetoes": ["301308 江波龙", "688808 联讯仪器", "688469 芯联集成-U", "300672 国科微"],
        },
    }
    with open(OUT_DIR / "cross_audit_report.json", "w", encoding="utf-8") as fp:
        json.dump(cross_report, fp, indent=2, ensure_ascii=False)

    print(f"[CROSS-AUDIT DONE] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    print("\n=== ASTOCK TOP 10 FORENSIC VERDICTS ===")
    print(t10_df[["ib1_rank", "c6", "name", "forensic_light", "a2_surge_score", "q3_ded_np_qoq_pct", "gm_q3_qoq_pp", "ocf9_to_np9", "pe_use", "hold_pct_float", "verdict_headline"]].round(2).to_string(index=False))
    print("\n=== ASTOCK2 TOP 15 (10cm/20cm) ===")
    print(top15[["a2_rank", "c6", "name", "sw3", "resonance_tag", "forensic_light", "a2_surge_score", "pct_chg", "float_mv_yi", "amount_yi", "q3_ded_np_qoq_pct", "gm_q3_qoq_pp", "ocf9_to_np9", "pe_use", "fund_cnt", "hold_pct_float", "sweet_open_low", "sweet_open_high"]].round(2).to_string(index=False))
    print("\n=== ASTOCK2 30CM BSE WATCH ===")
    print(bj_pool[["bj_rank", "c6", "name", "sw3", "forensic_light", "pct_chg", "float_mv_yi", "amount_yi", "pe_use", "ocf9_to_np9", "cninfo_90d_live_summary"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
