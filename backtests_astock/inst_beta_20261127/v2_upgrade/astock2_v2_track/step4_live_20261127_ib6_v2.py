#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_live_20261127_ib6_v2.py
Produces final ib6_v2_30cm_audit.json combining:
  - End-to-end 2024-12-31 truncation 0.0 proof
  - Full IS/OOS/5Y/9.24/80bps/120bps/Double-Scissors/Factor-Ablation summary
  - 2026-11-27 close 30cm Switch + Escape Radar status for Monday 2026-11-30
  - Live Monday 2026-11-30 Top 5 30cm candidates with CNINFO 6m risk vetting,
    standalone Q3 YoY/QoQ financial check, and exact 1% * ADV20 capacity ceilings.
Zero yfinance / Zero akshare / SQLite mode=ro / Peak RSS < 1.8 GB.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
INST_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127"
OUT_DIR = INST_DIR / "v2_upgrade/astock2_v2_track"
CACHE_DIR = OUT_DIR / "_cache"
sys.path.insert(0, str(OUT_DIR))

from ib6_v2_engine import compute_bj30_scores, compute_bj30_switches


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def compute_q3_solo_map(c6_list: list[str]) -> dict[str, dict]:
    st = pd.read_parquet(
        ROOT / "sim-portfolio/data/a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "rev_yoy", "np_yoy"],
    )
    st["c6"] = st["code"].astype(str).str.slice(0, 6)
    st = st[(st["c6"].isin(c6_list)) & (st["report_date"] >= "2025-01-01") & (st["NOTICE_DATE"] <= "2026-11-27")]
    st = st.sort_values(["c6", "report_date", "NOTICE_DATE"]).drop_duplicates(["c6", "report_date"], keep="last")
    out: dict[str, dict] = {}
    for c6 in c6_list:
        g = st[st["c6"] == c6].set_index("report_date")
        if "2026-09-30" not in g.index or "2026-06-30" not in g.index:
            out[c6] = {"latest_rpt": str(g.index.max()) if len(g) else None}
            continue
        r9 = float(g.loc["2026-09-30", "TOTAL_OPERATE_INCOME"])
        r6 = float(g.loc["2026-06-30", "TOTAL_OPERATE_INCOME"])
        n9 = float(g.loc["2026-09-30", "PARENT_NETPROFIT"])
        n6 = float(g.loc["2026-06-30", "PARENT_NETPROFIT"])
        q3_r, q3_n = r9 - r6, n9 - n6
        q2_r = r6 - float(g.loc["2026-03-31", "TOTAL_OPERATE_INCOME"]) if "2026-03-31" in g.index else np.nan
        q2_n = n6 - float(g.loc["2026-03-31", "PARENT_NETPROFIT"]) if "2026-03-31" in g.index else np.nan
        q3_ry, q3_ny = np.nan, np.nan
        if "2025-09-30" in g.index and "2025-06-30" in g.index:
            pr = float(g.loc["2025-09-30", "TOTAL_OPERATE_INCOME"]) - float(g.loc["2025-06-30", "TOTAL_OPERATE_INCOME"])
            pn = float(g.loc["2025-09-30", "PARENT_NETPROFIT"]) - float(g.loc["2025-06-30", "PARENT_NETPROFIT"])
            if pr > 0:
                q3_ry = (q3_r / pr - 1.0) * 100.0
            if abs(pn) > 0:
                q3_ny = (q3_n / abs(pn) - np.sign(pn)) * 100.0
        q3_rq = (q3_r / q2_r - 1.0) * 100.0 if np.isfinite(q2_r) and q2_r > 0 else np.nan
        q3_nq = (q3_n / abs(q2_n) - np.sign(q2_n)) * 100.0 if np.isfinite(q2_n) and abs(q2_n) > 0 else np.nan
        out[c6] = {
            "latest_rpt": "2026-09-30",
            "q3_solo_rev_yi": round(q3_r / 1e8, 2),
            "q3_solo_np_wan": round(q3_n / 1e4, 1),
            "q3_solo_rev_yoy_pct": round(float(q3_ry), 1) if np.isfinite(q3_ry) else None,
            "q3_solo_np_yoy_pct": round(float(q3_ny), 1) if np.isfinite(q3_ny) else None,
            "q3_solo_rev_qoq_pct": round(float(q3_rq), 1) if np.isfinite(q3_rq) else None,
            "q3_solo_np_qoq_pct": round(float(q3_nq), 1) if np.isfinite(q3_nq) else None,
        }
    return out


def vet_cninfo_6m(c6_list: list[str]) -> dict[str, dict]:
    db_path = ROOT / "sim-portfolio/data/cninfo_notices_5y_pit.db"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    ph = ",".join(["?"] * len(c6_list))
    rows = con.execute(
        f"SELECT sec_code, ann_type, title, pub_datetime_cst FROM notices "
        f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= '2026-05-27' ORDER BY pub_datetime_cst DESC",
        c6_list,
    ).fetchall()
    con.close()
    active_red = ("拟减持", "立案", "处罚", "退市", "警示", "违规", "监管函", "问询函")
    cat_kw = ("回购", "中标", "合同", "业绩预告", "定增", "股权激励")
    by_c6: dict[str, list] = {c: [] for c in c6_list}
    for sc, at, tit, pdt in rows:
        by_c6[sc].append((str(pdt)[:16], str(at or ""), str(tit or "")))
    out: dict[str, dict] = {}
    for c6 in c6_list:
        lst = by_c6.get(c6, [])
        red = [f"[{pdt}] {tit}" for pdt, at, tit in lst if any(k in tit for k in active_red)]
        cats = [f"[{pdt}] {tit[:90]}" for pdt, at, tit in lst if any(k in tit for k in cat_kw)]
        out[c6] = {
            "n_notices_6m": len(lst),
            "active_red_flags": red[:5],
            "catalysts_6m": cats[:4],
            "has_active_reduction_or_reg": len(red) > 0,
        }
    return out


def main():
    t0 = time.time()
    bt = json.loads((CACHE_DIR / "ib6_v2_backtest_summary.json").read_text(encoding="utf-8"))
    valve_full = pd.read_parquet(OUT_DIR / "macro_trend_beta_valve_v2_pit.parquet")
    p1 = pd.read_parquet(INST_DIR / "v2_upgrade/p1_beta_valve/beta_valve_v2_pit.parquet", columns=["date", "valve_e", "valve_e_30cm"])
    valve_full = valve_full.merge(p1, on="date", how="left")
    sw_df = compute_bj30_switches(valve_full)
    row27 = sw_df.iloc[-1]
    row26 = sw_df.iloc[-2]

    feat = pd.read_parquet(CACHE_DIR / "bj30_features_full.parquet")
    sc27 = compute_bj30_scores(feat[feat["dt"] == "2026-11-27"].copy(), min_amt20=0.5)
    t27 = pd.read_parquet(
        INST_DIR / "monday_ib1_20261130/today_20261127_features.parquet",
        columns=["c6", "name", "close", "pct_chg", "sw1", "sw2", "pe_use", "g_pct", "peg_t0", "is_zt_t0", "list_days_t0"],
    )
    ranked = sc27[sc27["ib6_v2_score"].notna()].sort_values("ib6_v2_score", ascending=False).head(15).merge(t27, on="c6", how="left")
    c6s = ranked["c6"].tolist()
    q3_map = compute_q3_solo_map(c6s)
    cn_map = vet_cninfo_6m(c6s)

    raw_top15 = []
    clean_top5 = []
    for _, r in ranked.iterrows():
        c6 = str(r["c6"])
        q3 = q3_map.get(c6, {})
        cn = cn_map.get(c6, {})
        adv20 = float(r["amt20_yi"])
        cap_wan = round(adv20 * 100.0, 1)  # 1% * adv20 in 10k RMB
        q3_ny = q3.get("q3_solo_np_yoy_pct")
        q3_cliff = (q3_ny is not None) and (q3_ny <= -40.0)
        veto_reasons = []
        if cn.get("has_active_reduction_or_reg"):
            veto_reasons.append("ACTIVE_REDUCTION_OR_REG_NOTICE")
        if int(r["unlock_20d"]) == 1:
            veto_reasons.append("RECENT_20D_UNLOCK")
        if int(r["is_zt_t0"]) == 1:
            veto_reasons.append("T0_LIMIT_UP_30PCT")
        item = {
            "c6": c6,
            "name": str(r["name"]),
            "sw2": str(r["sw2"]),
            "close": round(float(r["close"]), 2),
            "ret_1d_pct": round(float(r["pct_chg"]), 2),
            "ret_5d_pct": round(float(r["ret_5d"]) * 100.0, 2),
            "ret_20d_pct": round(float(r["ret_20d"]) * 100.0, 2),
            "mcap_yi": round(float(r["mcap_yi"]), 2),
            "adv20_yi": round(adv20, 3),
            "max_capacity_1pct_adv20_wan": cap_wan,
            "ib6_v2_score": round(float(r["ib6_v2_score"]), 2),
            "f6_us_lag_20d": None if pd.isna(r["f6_us_lag_20d"]) else round(float(r["f6_us_lag_20d"]), 4),
            "f5_stk_to_a_theme_lag_20d": None if pd.isna(r["f5_stk_to_a_theme_lag_20d"]) else round(float(r["f5_stk_to_a_theme_lag_20d"]), 4),
            "f5_bj_amt_share_pct": round(float(r["f5_bj_amt_share"]) * 100.0, 3),
            "bp_pit": None if pd.isna(r["bp_pit"]) else round(float(r["bp_pit"]), 3),
            "pe_use": None if pd.isna(r["pe_use"]) else round(float(r["pe_use"]), 1),
            "ocf_ni_pit": None if pd.isna(r["ocf_ni_pit"]) else round(float(r["ocf_ni_pit"]), 2),
            "list_days": int(r["list_days_t0"]) if pd.notna(r["list_days_t0"]) else int(r["list_days"]),
            "q3_solo": q3,
            "q3_profit_cliff_flag": q3_cliff,
            "cninfo_6m": cn,
            "veto_reasons": veto_reasons,
        }
        raw_top15.append(item)
        if not veto_reasons and len(clean_top5) < 5:
            clean_top5.append(item)

    live_status = {
        "signal_close_date": str(row27["date"]),
        "execution_open_date": "2026-11-30",
        "switch_a2_ma10_esc": int(row27["sw_a2_ma10_esc"]),
        "switch_fus_ma10_esc": int(row27["sw_fus_ma10_esc"]),
        "switch_a2_broad_esc": int(row27["sw_a2_broad_esc"]),
        "p1_valve_e_30cm_20261126": int(row26["valve_e_30cm"]) if pd.notna(row26["valve_e_30cm"]) else None,
        "bj_escape_lock": int(row27["bj_escape_lock"]),
        "bj30_ew_index": round(float(row27["bj30_ew_index"]), 4),
        "bj30_ew_ma5": round(float(row27["bj30_ew_ma5"]), 4),
        "bj30_ew_ma10": round(float(row27["bj30_ew_ma10"]), 4),
        "bj30_tot_amt_yi": round(float(row27["bj30_tot_amt_yi"]), 2),
        "bj30_amt_ratio20": round(float(row27["bj30_amt_ratio20"]), 3),
        "bj30_mkt_amt_share_pct": round(float(row27["bj30_mkt_amt_share"]) * 100.0, 3),
        "bj30_mkt_share_pct250": round(float(row27["bj30_mkt_share_pct250"]), 3),
        "eligible_bj30_cnt_amt20_ge_05": int(sc27["ib6_v2_score"].notna().sum()),
        "monday_20261130_action": "GREEN_ON_30CM_SATELLITE" if int(row27["sw_a2_ma10_esc"]) == 1 else "OFF_CASH",
        "clean_top5_for_monday": clean_top5,
        "raw_quant_top15": raw_top15,
    }

    audit = {
        "module": "Module2_IB6_V2_30cm_BSE",
        "backtest_period": "2021-11-15 .. 2026-11-26",
        "truncation_2024_12_31": bt["truncation_2024_12_31"],
        "best_config": bt["best_config"],
        "exp_a_switch_ablation_80bps": bt["exp_a_switch_ablation_80bps"],
        "exp_b_exit_matrix": bt["exp_b_exit_matrix"],
        "exp_c_sensitivity": bt["exp_c_sensitivity"],
        "exp_d_double_scissors": bt["exp_d_double_scissors"],
        "live_20261127_for_monday_20261130": live_status,
        "peak_rss_mb": max(float(bt["peak_rss_mb"]), rss_mb()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = OUT_DIR / "ib6_v2_30cm_audit.json"
    out_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[SAVED] {out_path.name} | 11-27 30cm Switch={live_status['monday_20261130_action']} | elig={live_status['eligible_bj30_cnt_amt20_ge_05']} | RSS={audit['peak_rss_mb']} MB")
    print("\n=== MONDAY 2026-11-30 CLEAN TOP 5 (30cm Satellite, Live CNINFO Vetted) ===")
    for i, x in enumerate(clean_top5, 1):
        q = x["q3_solo"]
        print(f"  #{i} {x['c6']} {x['name']:5s} ({x['sw2']:4s}) | sc={x['ib6_v2_score']:5.1f} | px={x['close']:5.2f} ({x['ret_1d_pct']:+5.1f}%) | adv20={x['adv20_yi']:.2f}yi (1%cap={x['max_capacity_1pct_adv20_wan']:5.1f}wan) | Q3solo_ny={q.get('q3_solo_np_yoy_pct')}%, qoq={q.get('q3_solo_np_qoq_pct')}% | cliff={x['q3_profit_cliff_flag']}")
    print("\n=== VETOED TOP QUANT CANDIDATES (Transparency) ===")
    for x in raw_top15[:8]:
        if x["veto_reasons"]:
            print(f"  [VETO] {x['c6']} {x['name']} sc={x['ib6_v2_score']:.1f} -> {x['veto_reasons']} | {x['cninfo_6m']['active_red_flags'][:1]}")


if __name__ == "__main__":
    main()
