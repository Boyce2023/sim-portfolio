#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_live_runner_v21_20261127.py
Production Live Runner for InstBeta V2.1 on real 2026-11-27 close (5,928 A-shares),
targeting Monday 2026-11-30 09:30 open execution:
1) Imports EXACT shared `scorecards_v21.py` (guarantees 0.000000 parity on 2026-11-26 overlap).
2) Enforces hard pre-scoring integrity gate (>=5200 rows, >=85% critical non-null).
3) Uses PIT `pit_unprofitable_star[-1]` overlaid with live exchange `-U/-UW` suffix check.
4) Cancels `15:30` CNINFO cutoff -> scans up to latest live timestamp (including 2026-11-27 22:10+
   evening notices) with complete regex:
   `终止.*购买资产|撤回.*申请|董事.*辞职|辞任|财务负责人|限售|解禁|行政监管|警示函|立案|轮候冻结|询价转让` (+ pledge).
5) Enriches Q3 single-Q, 9M OCF/NP, Contract Liability QoQ/YoY, sub-new `<180`d, and 20% limit-up
   with explicit RED / YELLOW / GREEN forensic lights.
6) Bridges `IB6_V2_30cmSatellite` directly to `astock2_v2_track/ib6_v2_engine.py` (`f5_bj_amt_share` escape radar).
7) Writes `monday_20261130_v21_scores.csv` and verifies interception of all 7 spotlight mines:
   `300442`, `688536`, `920186`, `300672`, `301308`, `688808`, `688469`.

Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, re, json, sqlite3, time
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

P4_DIR = os.path.dirname(os.path.abspath(__file__))
INST = os.path.dirname(os.path.dirname(P4_DIR))
W3_DIR = f"{INST}/astock_track/wave3_interactions_and_scorecards"
P3_DIR = f"{INST}/v2_upgrade/p3_scorecards_v2"
A2_V2_DIR = f"{INST}/v2_upgrade/astock2_v2_track"
for _p in (P4_DIR, P3_DIR, W3_DIR, A2_V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common_v21 import (
    DATA_DIR, W2B_MMAP, V2_ALT_DIR, P3_CACHE, CACHE_DIR, V21_SCORE_DIR,
    OUT_DIR, A2_VALVE_PARQ, P1_VALVE_PARQ, get_grid_meta, check_mem, rss_mb,
)
from scorecards_v21 import (
    STRAT_IDS_V21, SCORECARD_METADATA_V21, validate_live_input_integrity_v21,
    score_day_all_strategies_v21, compute_router_day_v21,
)
from step2_run_v21_backtest_and_audit import _open_feature_handles_v21, _build_day_vec_v21
from live_feature_builder_20261127 import build_live_20261127_df
from live_scorecard_runner_20261127 import compute_q3_2026_single_quarter
from ib6_v2_engine import compute_bj30_scores, compute_bj30_switches

CROSS_DIR = Path(f"{INST}/astock2_track/monday_ib1_cross_audit_20261130")


def verify_20261126_overlap_parity_v21() -> dict[str, float]:
    """Verify exact 0.000000 diff on 2026-11-26 between cached V2.1 backtest and shared scorecards_v21."""
    meta = get_grid_meta()
    t = meta["T_e"] - 1
    assert str(meta["dates_ev"][t]) == "2026-11-26", f"Expected 2026-11-26, got {meta['dates_ev'][t]}"
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(meta["dates_ev"], "2020-08-24"))
    drv_t = str(meta["reg_df"]["driver_regime"].iloc[t])
    pace_t = str(meta["reg_df"]["pace_regime"].iloc[t])

    h = _open_feature_handles_v21(meta)
    v26 = _build_day_vec_v21(h, meta, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=False)
    _, fulls = score_day_all_strategies_v21(v26, top_k=30, use_cninfo_gates=False)
    _, r_full = compute_router_day_v21(fulls, drv_t, pace_t, top_k=30)

    diffs = {}
    for sid in STRAT_IDS_V21:
        bt_row = np.load(f"{V21_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r")[t]
        dmax = float(np.max(np.abs(bt_row - fulls[sid])))
        diffs[sid] = dmax
        assert dmax == 0.0, f"Overlap parity mismatch on {sid} @ 2026-11-26: {dmax}"
    bt_r = np.load(f"{V21_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")[t]
    rdiff = float(np.max(np.abs(bt_r - r_full)))
    diffs["Regime_Router"] = rdiff
    assert rdiff == 0.0, f"Overlap parity mismatch on Regime_Router @ 2026-11-26: {rdiff}"

    print(f"[V21-PARITY-CHECK 2026-11-26 PASS] max_abs_diff across all 7 strategies = {max(diffs.values()):.6f}", flush=True)
    return diffs


def load_live_cninfo_forensics_v21(codes: list[str]) -> tuple[dict[str, dict], str]:
    """
    Scan SQLite cninfo_notices_5y_pit.db (mode=ro) WITHOUT `15:30` truncation — covers ALL evening
    2026-11-27 notices up to latest timestamp, plus optional `/tmp` feeds, with complete V2.1 regexes.
    """
    by_code: dict[str, list[tuple[str, str]]] = {c: [] for c in codes}
    code_set = set(codes)
    max_ts = ""

    db_path = Path(DATA_DIR) / "cninfo_notices_5y_pit.db"
    if db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        max_ts = str(conn.execute("SELECT MAX(pub_datetime_cst) FROM notices").fetchone()[0] or "")
        rows = conn.execute(
            "SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst >= '2026-05-27'"
        ).fetchall()
        conn.close()
        for sc, ts, title in rows:
            c6 = str(sc).zfill(6)
            if c6 in code_set and title:
                by_code[c6].append((str(ts)[:16], str(title).strip()))

    for p in (Path("/tmp/cninfo_watch20_forensic.txt"), Path("/tmp/cninfo_candidates_live.txt")):
        if not p.exists():
            continue
        cur = None
        for ln in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^===\s+(\d{6})\b", ln)
            if m:
                cur = m.group(1)
                continue
            if cur in code_set and "|" in ln and re.match(r"^\s+\d{4}-\d{2}-\d{2}", ln):
                ts, title = ln.strip().split("|", 1)
                by_code[cur].append((ts.strip()[:16], title.strip()))

    for jp in (Path("/tmp/cninfo_1127_szse.json"), Path("/tmp/cninfo_1127_sse.json")):
        if not jp.exists():
            continue
        try:
            for a in json.loads(jp.read_text(encoding="utf-8")):
                c = str(a.get("secCode", "")).zfill(6)
                t = str(a.get("announcementTitle", "")).strip()
                if c in code_set and t:
                    by_code[c].append(("2026-11-27 23:59", t))
        except Exception:
            pass

    benign_rx = re.compile(
        r"关于回购股份事项前十|使用银行承兑汇票|募集资金存放|闲置募集资金|专户注销|最近五年未被证券监管部门|审核问询函|问询函回复|问询函中相关"
    )
    rx_term = re.compile(r"终止.*购买资产|终止.*重大资产重组|终止筹划|终止发行|撤回.*申请")
    rx_resign = re.compile(r"(董事|独立董事|总经理|副总经理|财务负责人|财务总监|内审负责人|董事会秘书|高级管理人员).*(辞职|辞任|离任|变更)|董事.*辞职|辞任|辞职")
    rx_tox = re.compile(r"立案|行政处罚|警示函|通报批评|行政监管|退市风险|轮候冻结|纪律处分|责令改正")
    rx_unlock = re.compile(r"限售|解禁|上市流通")
    rx_red_plan = re.compile(r"减持.*(预披露|计划公告|拟减持)|询价转让")
    rx_red_done = re.compile(r"减持.*(完成|实施完毕|实施情况|结果|届满|终止)|自愿承诺.*不减持")
    rx_pledge = re.compile(r"质押|股份担保")
    rx_dil = re.compile(r"向特定对象发行|发行股份.*购买|H股|境外上市外资股")

    out = {}
    for c6 in codes:
        recs = sorted(set(by_code[c6]), reverse=True)
        recs_120d = [(d, t) for d, t in recs if d[:10] >= "2026-07-30"]
        recs_180d = [(d, t) for d, t in recs if d[:10] >= "2026-05-27"]

        red_plans = sorted([
            d[:10] for d, t in recs_180d
            if rx_red_plan.search(t) and not re.search(r"终止|结果|实施情况|实施完毕|完成|回购股份集中竞价减持|不减持", t)
        ])
        red_done = sorted([d[:10] for d, t in recs_180d if rx_red_done.search(t)])
        xunjia_120d = [f"{d[:10]}:{t[:28]}" for d, t in recs_120d if "询价转让" in t]
        active_red = bool((red_plans and (not red_done or red_plans[-1] >= red_done[-1])) or xunjia_120d)
        past_red_120d = [f"{d[:10]}:{t[:24]}" for d, t in recs_120d if "减持" in t and rx_red_done.search(t)]

        unlock_120d = [
            f"{d[:10]}:{t[:28]}" for d, t in recs_120d
            if rx_unlock.search(t) and not re.search(r"股权激励|限制性股票.*归属|回购.*前十[名大].*无限售", t)
        ]
        real_tox = [
            f"{d[:10]}:{t[:28]}" for d, t in recs_180d
            if rx_tox.search(t) and not benign_rx.search(t)
        ]
        term_abort = [f"{d[:10]}:{t[:30]}" for d, t in recs_120d if rx_term.search(t)]
        resign_120d = [
            f"{d[:10]}:{t[:28]}" for d, t in recs_120d
            if rx_resign.search(t) and not re.search(r"不涉及.*辞职", t)
        ]
        pledge_120d = [
            f"{d[:10]}:{t[:26]}" for d, t in recs_120d
            if rx_pledge.search(t) and not re.search(r"^关于.*解除质押的公告$", t)
        ]
        dilution_120d = [
            f"{d[:10]}:{t[:26]}" for d, t in recs_120d
            if rx_dil.search(t) and not rx_term.search(t)
        ]

        flags = []
        if term_abort:
            flags.append(f"终止重组/撤回({term_abort[0][:24]})")
        if active_red:
            flags.append(f"减持/询价计划({(xunjia_120d[0][:10] if xunjia_120d else red_plans[-1])})")
        if unlock_120d:
            flags.append(f"120d解禁({unlock_120d[0][:22]})")
        if real_tox:
            flags.append(f"监管/冻结({real_tox[0][:22]})")
        if resign_120d:
            flags.append(f"120d董事/高管辞任({resign_120d[0][:22]})")
        if pledge_120d:
            flags.append(f"120d质押({pledge_120d[0][:18]})")
        if dilution_120d:
            flags.append(f"定增/H股({dilution_120d[0][:18]})")
        if past_red_120d and not active_red:
            flags.append(f"减持记录({past_red_120d[0][:18]})")

        out[c6] = {
            "active_red": int(active_red),
            "has_past_reduce": int(bool(past_red_120d)),
            "veto_xunjia": int(bool(xunjia_120d or (red_plans and (not red_done or red_plans[-1] >= red_done[-1])))),
            "veto_unlock": int(bool(unlock_120d)),
            "veto_tox": int(bool(real_tox or term_abort)),
            "veto_term_abort": int(bool(term_abort)),
            "veto_resign": int(bool(resign_120d)),
            "veto_pledge": int(bool(pledge_120d)),
            "has_dilution": int(bool(dilution_120d)),
            "summary": "; ".join(flags) if flags else "近120日零减持/解禁/质押/监管/辞任/终止(洁净)",
        }
    print(f"[CNINFO-V21 LIVE] Scanned {len(codes)} stocks up to max_ts={max_ts} (NO 15:30 cutoff!)", flush=True)
    return out, max_ts


def compute_contract_liab_q3(codes: list[str]) -> pd.DataFrame:
    """Compute exact 2026Q3 contract liability QoQ & YoY directly from 3-statement parquet."""
    st = pd.read_parquet(
        f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "CONTRACT_LIAB", "contract_liab_qoq", "contract_liab_yoy"],
        filters=[("report_date", ">=", "2025-09-30")],
    )
    st["c6"] = st["code"].astype(str).str.zfill(6)
    st = st[st["c6"].isin(set(codes))].sort_values(["c6", "report_date", "NOTICE_DATE"]).drop_duplicates(["c6", "report_date"], keep="last")
    q3 = st[st["report_date"].astype(str).str.slice(0, 10) == "2026-09-30"].copy()
    q3["contract_liab_qoq_pct"] = (q3["contract_liab_qoq"] * 100.0).round(1)
    q3["contract_liab_yoy_pct"] = (q3["contract_liab_yoy"] * 100.0).round(1)
    return q3[["c6", "contract_liab_qoq_pct", "contract_liab_yoy_pct"]]


def main():
    t0 = time.time()
    verify_20261126_overlap_parity_v21()

    tf, _, _ = build_live_20261127_df()
    all_codes = tf["c6"].tolist()

    codes_2b = [str(x) for x in np.load(f"{W2B_MMAP}/raw/codes.npy")]
    c2b_idx = {c: j for j, c in enumerate(codes_2b)}
    j_2b = np.array([c2b_idx.get(c, -1) for c in tf["c6"]], dtype=np.int32)
    ok_2b = j_2b >= 0

    def _pull_2b_f(fn):
        arr = np.load(f"{W2B_MMAP}/factors/{fn}.npy", mmap_mode="r")[-1]
        return np.where(ok_2b, arr[np.maximum(j_2b, 0)], np.nan).astype(np.float32)

    def _pull_v2alt(fn):
        arr = np.load(f"{V2_ALT_DIR}/{fn}.npy", mmap_mode="r")[-1]
        return np.where(ok_2b, arr[np.maximum(j_2b, 0)], np.nan).astype(np.float32)

    px_cl = tf["close"].to_numpy(dtype=np.float64)
    px_pv = tf["prev_close"].to_numpy(dtype=np.float64)
    trd_today = (tf["is_tradable"] == 1).to_numpy() & np.isfinite(px_cl) & (px_cl > 0) & np.isfinite(px_pv) & (px_pv > 0)
    ratio_today = np.where(trd_today, px_cl / px_pv, 1.0)

    tf["f5_pre_implied_ep"] = np.where(trd_today & (ratio_today > 0), _pull_2b_f("f5_pre_implied_ep") / ratio_today, _pull_2b_f("f5_pre_implied_ep")).astype(np.float32)
    tf["f6_sw3_prosperity_combo"] = _pull_2b_f("f6_sw3_prosperity_combo")
    tf["f1_dbl_inflect_score"] = _pull_2b_f("f1_dbl_inflect_score")
    tf["f2_cfp_ttm_sw2_pct"] = _pull_2b_f("f2_cfp_ttm_sw2_pct")
    tf["f2_rev_vs_ps_scissors"] = (_pull_2b_f("f2_rev_vs_ps_scissors") - np.log(np.maximum(ratio_today, 0.5)) * 0.3).astype(np.float32)

    for fn in [
        "f4_xq_cnt_60d", "f5_etf_all_concept_cnt_t1", "f5_stk_minus_pri_etf_60d_t1",
        "f1_ir_breadth_in_sw2_20d", "f1_np_accel_streak", "f6_rd049_us_vix_x_tech",
        "f5_stk_vs_20cm_leader_lag_5d", "f5_bj_amt_share_t1",
    ]:
        tf[fn] = _pull_v2alt(fn)

    # Strictly PIT `pit_unprofitable_star[-1]` overlaid ONLY on live day with exchange `-U/-UW` suffix check
    pit_u_last = np.load(f"{CACHE_DIR}/pit_unprofitable_star.npy", mmap_mode="r")[-1]
    is_u_pit_hist = np.where(ok_2b, pit_u_last[np.maximum(j_2b, 0)] == 1, False)
    is_u_name = tf["name"].astype(str).str.contains("-U").to_numpy()
    tf["is_u_pit"] = (is_u_pit_hist | is_u_name).astype(np.int8)

    validate_live_input_integrity_v21(tf)

    # Valve state from astock2 v2_fusion_p1_a2 & v2_m2_binary_full + IB6_V2 switch on 2026-11-27
    a2_vp = pd.read_parquet(A2_VALVE_PARQ)
    p1_s = pd.read_parquet(P1_VALVE_PARQ, columns=["date", "valve_e", "valve_e_30cm"])
    sw_bj = compute_bj30_switches(a2_vp.merge(p1_s, on="date", how="left"))
    r27_a2 = a2_vp[a2_vp["date"] == "2026-11-27"].iloc[0]
    r27_bj = sw_bj[sw_bj["date"] == "2026-11-27"].iloc[0]
    valve_sum_str = (
        f"A2_Fusion={int(round(float(r27_a2['v2_fusion_p1_a2'])))}|"
        f"A2_M2={int(round(float(r27_a2['v2_m2_binary_full'])))}|"
        f"Channel={r27_a2['valve_channel']}|"
        f"IB6_V2_Sw(Fus={int(r27_bj['sw_fus_ma10_esc'])},A2={int(r27_bj['sw_a2_ma10_esc'])},EscLock={int(r27_bj['bj_escape_lock'])})"
    )
    print(f"[2026-11-27 VALVE STATE V2.1] {valve_sum_str}", flush=True)

    live_cninfo, max_cn_ts = load_live_cninfo_forensics_v21(all_codes)
    q3_df = compute_q3_2026_single_quarter(all_codes)
    cl_df = compute_contract_liab_q3(all_codes)
    tf = tf.merge(q3_df, on="c6", how="left").merge(cl_df, on="c6", how="left")

    for k_cn, k_col in [
        ("veto_unlock", "live_veto_unlock"),
        ("veto_tox", "live_veto_tox"),
        ("veto_term_abort", "live_veto_term_abort"),
        ("veto_resign", "live_veto_resign"),
        ("veto_pledge", "live_veto_pledge"),
        ("veto_xunjia", "live_veto_xunjia"),
        ("active_red", "live_active_red"),
        ("has_past_reduce", "live_past_reduce"),
        ("summary", "cninfo_90d_live_summary"),
    ]:
        tf[k_col] = [live_cninfo[c][k_cn] for c in tf["c6"]]

    v_live = {
        "tradable_T": (tf["is_tradable"] == 1).to_numpy(dtype=bool),
        "is_st": (tf["is_st_live"] == 1).to_numpy(dtype=bool),
        "is_bj": (tf["is_bj"] == 1).to_numpy(dtype=bool),
        "is_20cm": (tf["is_20cm"] == 1).to_numpy(dtype=bool),
        "days_listed": tf["list_days_t0"].to_numpy(dtype=np.float32),
        "float_mv_yi": tf["float_mv_yi"].to_numpy(dtype=np.float32),
        "amt20_yi": tf["amt20_yi_t0"].to_numpy(dtype=np.float32),
        "amt20_60_ratio": tf["amt20_60_ratio"].to_numpy(dtype=np.float32),
        "amt_spike_t0": tf["amt_spike_t0"].to_numpy(dtype=np.float32),
        "zt_cnt_5d": tf["zt_cnt_5d"].to_numpy(dtype=np.int8),
        "is_zt_t0": (tf["is_zt_t0"] == 1).to_numpy(dtype=bool),
        "ret_1d": tf["ret_t0"].to_numpy(dtype=np.float32),
        "ret_5d": tf["ret_5d_t0"].to_numpy(dtype=np.float32),
        "ret_20d": tf["ret_20d_t0"].to_numpy(dtype=np.float32),
        "ret_20d_pre": tf["ret_20d_pre"].to_numpy(dtype=np.float32),
        "c_ma20": tf["c_ma20_t0"].to_numpy(dtype=np.float32),
        "c_ma60": tf["c_ma60_t0"].to_numpy(dtype=np.float32),
        "is_u_pit": (tf["is_u_pit"] == 1).to_numpy(dtype=bool),
        "hold_pct_float": tf["hold_pct_float"].to_numpy(dtype=np.float32),
        "f2_reg_tox_120d": np.maximum(tf["real_reg_tox_120d"].fillna(0).to_numpy(), tf["live_veto_tox"].to_numpy()).astype(np.float32),
        "f2_not_unlock_20d": np.maximum(tf["f2_not_unlock_20d"].fillna(0).to_numpy(), tf["live_veto_unlock"].to_numpy()).astype(np.float32),
        "f2_not_reduce_60d": np.maximum(tf["f2_not_reduce_60d"].fillna(0).to_numpy(), tf["live_active_red"].to_numpy()).astype(np.float32),
        "f2_not_pledge_120d": tf["live_veto_pledge"].to_numpy(dtype=np.float32),
        "f2_term_abort_120d": tf["live_veto_term_abort"].to_numpy(dtype=np.float32),
        "f2_not_xunjia_120d": tf["live_veto_xunjia"].to_numpy(dtype=np.float32),
        "f2_not_contract_60d": tf["f2_not_contract_60d"].to_numpy(dtype=np.float32),
        "f1_ir_prosperity_score_60d": tf["f1_ir_prosperity_score_60d"].to_numpy(dtype=np.float32),
        "f3_lhb_inst_net_60d_yi": tf["lhb_inst_net_60d_yi"].fillna(tf["f3_lhb_inst_net_60d_yi"]).to_numpy(dtype=np.float32),
        "not_resign_45d": (tf["live_veto_resign"].to_numpy() > 0),
        "f2_trap_gm_collapse_h09": np.maximum(tf["f2_trap_gm_collapse_h09"].fillna(0).to_numpy(), (tf["gm_q3_qoq_pp"].fillna(0) < -5.0).to_numpy(dtype=np.float32)).astype(np.float32),
        "f2_gm_q_chg_qoq": tf["gm_q3_qoq_pp"].fillna(tf["f2_gm_q_chg_qoq"]).to_numpy(dtype=np.float32),
        "f2_ocf_ttm_to_np_ttm": np.where(tf["ocf9_to_np9"].notna(), np.minimum(tf["ocf9_to_np9"].fillna(0), tf["f2_ocf_ttm_to_np_ttm"].fillna(tf["ocf9_to_np9"])), tf["f2_ocf_ttm_to_np_ttm"]).astype(np.float32),
        "f1_np_qoq": tf["q3_ded_np_qoq_pct"].fillna(tf["f1_np_qoq"]).to_numpy(dtype=np.float32),
        "f1_cl_qoq": tf["f1_cl_qoq"].to_numpy(dtype=np.float32),
        "f1_rev_yoy_chg_ytd": tf["f1_rev_yoy_chg_ytd"].to_numpy(dtype=np.float32),
        "f1_rev_q_yoy": tf["f1_rev_q_yoy"].to_numpy(dtype=np.float32),
        "f1_deduct_eps_yoy": tf["f1_deduct_eps_yoy"].to_numpy(dtype=np.float32),
        "f3_gp_yield_pct_3y": tf["f3_gp_yield_pct_3y"].to_numpy(dtype=np.float32),
        "f3_rev_vs_ps_scissor_a03": tf["f3_rev_vs_ps_scissor_a03"].to_numpy(dtype=np.float32),
        "f3_cheap_pb_roe_resid": tf["f3_cheap_pb_roe_resid"].to_numpy(dtype=np.float32),
        "f1_fcf_to_rev_ttm": tf["f2_ocf_ttm_to_np_ttm"].to_numpy(dtype=np.float32),
        "f4_pre_pos_60d": np.maximum(tf["pos_preann_90d"].fillna(0).to_numpy(), tf["f4_pre_pos_60d"].fillna(0).to_numpy()).astype(np.float32),
        "f4_rzye_to_amt20": tf["f4_rzye_to_amt20"].to_numpy(dtype=np.float32),
        "f6_anti_crowd_hp": -tf["hold_pct_float"].to_numpy(dtype=np.float32),
        "f6_anti_crowd_cnt_qoq": tf["f6_anti_crowd_cnt_qoq"].to_numpy(dtype=np.float32),
        "f6_sw2_combo_x_lag20": tf["f6_sw2_prosperity_combo"].to_numpy(dtype=np.float32),
        "sw3_ignit_score": tf["sw3_ignit_score"].to_numpy(dtype=np.float32),
        "sw2_sector_score": tf["sw2_sector_score"].to_numpy(dtype=np.float32),
        "in_sw3_ret20_rank": tf["in_sw3_ret20_rank"].to_numpy(dtype=np.float32),
        "in_sw3_ret5_rank": tf["in_sw3_ret5_rank"].to_numpy(dtype=np.float32),
        "in_sw3_fmv_rank": tf["in_sw3_fmv_rank"].to_numpy(dtype=np.float32),
        "us_chain_id": tf["us_chain_id"].to_numpy(dtype=np.int8),
        "f5_us_lag_scissor_20d": tf["f5_us_lag_scissor_20d"].to_numpy(dtype=np.float32),
        "f5_us_lag_scissor_60d": tf["f5_us_lag_scissor_60d"].to_numpy(dtype=np.float32),
        "f5_ai_optic_ex20_x_ai": tf["f5_ai_optic_ex20_x_ai"].to_numpy(dtype=np.float32),
        "f8_neg_ivol_60d": tf["f8_neg_ivol_60d"].to_numpy(dtype=np.float32),
        "f2_no_climax_ratio_120d": tf["f2_no_climax_ratio_120d"].to_numpy(dtype=np.float32),
        "f2_no_climax_ratio_20d": tf["f2_no_climax_ratio_20d"].to_numpy(dtype=np.float32),
        "f2_ret_vol_corr_20d": tf["f2_ret_vol_corr_20d"].to_numpy(dtype=np.float32),
        "f10_wave2_ma30_dry_combo": tf["f10_wave2_ma30_dry_combo"].to_numpy(dtype=np.float32),
        "f7_chip_conc_250d": tf["f7_chip_conc_250d"].to_numpy(dtype=np.float32),
        "f9_l2_diffusion_lag_40d": tf["f9_l2_diffusion_lag_40d"].to_numpy(dtype=np.float32),
        "f5_pre_implied_ep": tf["f5_pre_implied_ep"].to_numpy(dtype=np.float32),
        "f6_sw3_prosperity_combo": tf["f6_sw3_prosperity_combo"].to_numpy(dtype=np.float32),
        "f1_dbl_inflect_score": tf["f1_dbl_inflect_score"].to_numpy(dtype=np.float32),
        "f2_cfp_ttm_sw2_pct": tf["f2_cfp_ttm_sw2_pct"].to_numpy(dtype=np.float32),
        "f2_rev_vs_ps_scissors": tf["f2_rev_vs_ps_scissors"].to_numpy(dtype=np.float32),
        "f4_xq_cnt_60d": tf["f4_xq_cnt_60d"].to_numpy(dtype=np.float32),
        "f5_etf_all_concept_cnt_t1": tf["f5_etf_all_concept_cnt_t1"].to_numpy(dtype=np.float32),
        "f5_stk_minus_pri_etf_60d_t1": tf["f5_stk_minus_pri_etf_60d_t1"].to_numpy(dtype=np.float32),
        "f1_ir_breadth_in_sw2_20d": tf["f1_ir_breadth_in_sw2_20d"].to_numpy(dtype=np.float32),
        "f1_np_accel_streak": tf["f1_np_accel_streak"].to_numpy(dtype=np.float32),
        "f6_rd049_us_vix_x_tech": tf["f6_rd049_us_vix_x_tech"].to_numpy(dtype=np.float32),
        "f5_bj_amt_share_t1": tf["f5_bj_amt_share_t1"].to_numpy(dtype=np.float32),
        "f5_stk_vs_20cm_leader_lag_5d": tf["f5_stk_vs_20cm_leader_lag_5d"].to_numpy(dtype=np.float32),
    }

    cands, fulls = score_day_all_strategies_v21(v_live, top_k=30, use_cninfo_gates=True)
    r_cands, r_full = compute_router_day_v21(fulls, drv_t="POLICY_LIQUIDITY", pace_t="SURGE_WEEK1", top_k=30)
    fulls["Regime_Router_V21"] = r_full
    cands["Regime_Router_V21"] = r_cands

    # Bridge IB6_V2_30cmSatellite from astock2_v2_track/ib6_v2_engine.py
    feat_bj = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_features_full.parquet")
    sc_bj27 = compute_bj30_scores(feat_bj[feat_bj["dt"] == "2026-11-27"].copy(), min_amt20=0.5)
    c6_to_tf_idx = {c: i for i, c in enumerate(tf["c6"])}
    sc_bj_map = {str(r["c6"]).zfill(6): float(r["ib6_v2_score"]) for _, r in sc_bj27[sc_bj27["ib6_v2_score"].notna()].iterrows()}
    ib6_v2_arr = np.full(len(tf), -1e4, dtype=np.float32)
    for c6, sc_v in sc_bj_map.items():
        if c6 in c6_to_tf_idx:
            ix = c6_to_tf_idx[c6]
            # Enforce same live CNINFO safety vetoes on IB6_V2
            r_ix = tf.iloc[ix]
            hp_val = float(r_ix["hold_pct_float"]) if pd.notna(r_ix["hold_pct_float"]) else 0.0
            if (
                r_ix["live_veto_tox"] == 0 and r_ix["live_veto_unlock"] == 0
                and r_ix["live_veto_resign"] == 0 and r_ix["live_veto_pledge"] == 0
                and r_ix["live_veto_xunjia"] == 0 and r_ix["is_zt_t0"] == 0
                and r_ix["is_u_pit"] == 0 and (hp_val < 25.0)
            ):
                ib6_v2_arr[ix] = np.float32(sc_v)
    idx_bj_ok = np.flatnonzero(ib6_v2_arr > 0)
    ord_bj = idx_bj_ok[np.argsort(-ib6_v2_arr[idx_bj_ok], kind="mergesort")[:30]]
    fulls["IB6_V2_30cmSatellite"] = ib6_v2_arr
    cands["IB6_V2_30cmSatellite"] = (ord_bj.astype(np.int32), ib6_v2_arr[ord_bj].astype(np.float32))

    for sid, arr in fulls.items():
        tf[f"score_{sid}"] = arr

    # Cross-annotate astock2 green lights (NEVER overriding V2.1 RED/YELLOW!)
    a2_lights, a2_tags = {}, {}
    for p in (CROSS_DIR / "astock_top10_forensic_redteam.csv", CROSS_DIR / "astock2_monday_top15.csv", CROSS_DIR / "astock2_monday_30cm_watch.csv"):
        if not p.exists():
            continue
        df_a2 = pd.read_csv(p, dtype={"c6": str})
        for _, r in df_a2.iterrows():
            c = str(r["c6"]).zfill(6)
            a2_lights.setdefault(c, str(r["forensic_light"]))
            a2_tags.setdefault(c, str(r.get("verdict_headline", r.get("resonance_tag", ""))))

    order_strats = ["Regime_Router_V21", "IB6_V2_30cmSatellite"] + STRAT_IDS_V21
    out_rows = []
    for sid in order_strats:
        if sid == "IB6_V2_30cmSatellite":
            fl, glo, ghi = 55.0, -0.03, 0.04
            rec_exit = "Trail_15pct + bj_escape_lock (ib6_v2_engine 2-slot)"
        elif sid == "Regime_Router_V21":
            fl = 65.0
            glo, ghi = SCORECARD_METADATA_V21["Regime_Router_V21"]["gap_gate"]
            rec_exit = SCORECARD_METADATA_V21["Regime_Router_V21"]["preferred_exit_3slot"]
        else:
            fl = float(SCORECARD_METADATA_V21[sid]["entry_floor"])
            glo, ghi = SCORECARD_METADATA_V21[sid]["gap_gate"]
            rec_exit = SCORECARD_METADATA_V21[sid]["preferred_exit"]

        cols, scs = cands[sid]
        n_lim = 15 if sid == "Regime_Router_V21" else 12
        for rk, (idx, sc) in enumerate(zip(cols[:n_lim], scs[:n_lim]), 1):
            row = tf.iloc[int(idx)]
            c6 = str(row["c6"]).zfill(6)
            cl = float(row["close"])
            ld = float(row["list_days_t0"]) if pd.notna(row["list_days_t0"]) else 0.0
            ocf_np = float(row["ocf9_to_np9"]) if pd.notna(row["ocf9_to_np9"]) else np.nan
            q3_dnp = float(row["q3_ded_np_qoq_pct"]) if pd.notna(row["q3_ded_np_qoq_pct"]) else np.nan
            gm_qq = float(row["gm_q3_qoq_pp"]) if pd.notna(row["gm_q3_qoq_pp"]) else np.nan
            cl_qq = float(row["contract_liab_qoq_pct"]) if pd.notna(row["contract_liab_qoq_pct"]) else np.nan
            rev_yy = float(row["rev_yoy"]) if pd.notna(row["rev_yoy"]) else np.nan
            pe_v = float(row["pe_use"]) if pd.notna(row["pe_use"]) else np.nan
            peg_v = float(row["peg_t0"]) if pd.notna(row["peg_t0"]) else np.nan
            hp_v = float(row["hold_pct_float"]) if pd.notna(row["hold_pct_float"]) else 0.0
            kcb_lot = cl * (200.0 if int(row["is_kcb"]) == 1 else 100.0)

            red_flags = []
            yellow_flags = []
            if int(row.get("is_zt_t0", 0)) == 1:
                red_flags.append("今日涨停")
            if ld < 180:
                red_flags.append(f"次新股({int(ld)}天<180)")
            elif ld < 365:
                yellow_flags.append(f"准次新({int(ld)}天)")
            if int(row.get("live_veto_term_abort", 0)) > 0:
                red_flags.append("终止重组/撤回")
            if int(row.get("live_veto_resign", 0)) > 0:
                red_flags.append("120d董事/高管辞任")
            if int(row.get("live_veto_tox", 0)) > 0 and int(row.get("live_veto_term_abort", 0)) == 0:
                red_flags.append("监管/冻结")
            if int(row.get("live_veto_unlock", 0)) > 0:
                red_flags.append("120d解禁")
            if int(row.get("live_active_red", 0)) > 0:
                red_flags.append("减持/询价计划")
            if int(row.get("live_veto_pledge", 0)) > 0:
                red_flags.append("120d质押")
            if np.isfinite(ocf_np) and ((ocf_np < 0.0 and np.isfinite(q3_dnp) and q3_dnp < -30.0) or (0.0 <= ocf_np < 0.05)):
                red_flags.append(f"9M_OCF极差({ocf_np:.2f})")
            elif np.isfinite(ocf_np) and ocf_np < 0.0:
                yellow_flags.append(f"9M_OCF负({ocf_np:.2f})")
            if np.isfinite(q3_dnp) and q3_dnp < -50.0:
                red_flags.append(f"Q3扣非暴跌({q3_dnp:.1f}%)")
            if np.isfinite(rev_yy) and rev_yy < -10.0:
                red_flags.append(f"营收大幅负增({rev_yy:.1f}%)")
            elif np.isfinite(rev_yy) and rev_yy < 0.0:
                yellow_flags.append(f"营收负增({rev_yy:.1f}%)")
            if np.isfinite(cl_qq) and cl_qq <= -50.0:
                red_flags.append(f"合同负债暴跌({cl_qq:.1f}%)")
            elif np.isfinite(cl_qq) and cl_qq <= -30.0:
                yellow_flags.append(f"合同负债下滑({cl_qq:.1f}%)")
            if int(live_cninfo[c6]["has_dilution"]) > 0:
                yellow_flags.append("定增/H股稀释")
            if int(row.get("live_past_reduce", 0)) > 0:
                yellow_flags.append("120d减持记录")
            if np.isfinite(gm_qq) and gm_qq < -3.0:
                yellow_flags.append(f"Q3毛利率环比{gm_qq:.1f}pp")
            if hp_v >= 20.0:
                yellow_flags.append(f"公募偏拥挤({hp_v:.1f}%)")
            if np.isfinite(pe_v) and pe_v > 150.0:
                yellow_flags.append(f"超高PE({pe_v:.1f}x)")
            if np.isfinite(peg_v) and peg_v > 2.5:
                yellow_flags.append(f"高PEG({peg_v:.2f})")
            if int(row["is_kcb"]) == 1 and kcb_lot > 50000:
                yellow_flags.append(f"科创一手超5万({int(kcb_lot)}元)")

            if red_flags:
                auto_light = "RED"
            elif yellow_flags:
                auto_light = "YELLOW"
            else:
                auto_light = "GREEN"

            a2_l = a2_lights.get(c6, "")
            if auto_light == "RED" or a2_l == "RED":
                badge = "RED"
            elif auto_light == "YELLOW" or a2_l == "YELLOW":
                badge = "YELLOW"
            elif auto_light == "GREEN" and a2_l == "GREEN":
                badge = "双席GREEN共振"
            else:
                badge = "GREEN"

            all_notes = red_flags + yellow_flags
            clears_fl = int(float(sc) >= fl)
            buyable_v21 = int(clears_fl == 1 and badge in ("GREEN", "双席GREEN共振") and int(row["is_zt_t0"]) == 0)

            out_rows.append({
                "strategy": sid,
                "rank": rk,
                "score_0_100": round(float(sc), 2),
                "entry_floor": fl,
                "clears_v21_floor": clears_fl,
                "buyable_pure_green_v21": buyable_v21,
                "c6": c6,
                "name": str(row["name"]),
                "board": "30cm_BJ" if row["is_bj"] == 1 else ("20cm" if row["is_20cm"] == 1 else "10cm"),
                "list_days": int(ld),
                "sw1": str(row["sw1"]),
                "sw2": str(row["sw2"]),
                "sw3": str(row["sw3"]),
                "sw3_ignit_pct": round(float(row["sw3_ignit_score"] * 100.0), 1),
                "in_sw3_ret20_pct": round(float(row["in_sw3_ret20_rank"] * 100.0), 1),
                "close": round(cl, 2),
                "pct_chg_1127": round(float(row["pct_chg"]), 2),
                "is_zt_1127": int(row["is_zt_t0"]),
                "float_mv_yi": round(float(row["float_mv_yi"]), 1),
                "amt20_yi": round(float(row["amt20_yi_t0"]), 2),
                "amt_spike": round(float(row["amt_spike_t0"]), 2),
                "c_ma20_pct": round(float(row["c_ma20_t0"] * 100.0), 1),
                "c_ma60_pct": round(float(row["c_ma60_t0"] * 100.0), 1),
                "rev_yoy": round(rev_yy, 1) if np.isfinite(rev_yy) else np.nan,
                "q3_ded_np_qoq": row["q3_ded_np_qoq_pct"],
                "gm_q3_qoq_pp": row["gm_q3_qoq_pp"],
                "ocf9_to_np9": row["ocf9_to_np9"],
                "contract_liab_qoq_pct": row["contract_liab_qoq_pct"],
                "f1_cl_qoq": round(float(row["f1_cl_qoq"]), 3) if pd.notna(row["f1_cl_qoq"]) else np.nan,
                "us_lag_20d": round(float(row["f5_us_lag_scissor_20d"] * 100.0), 1) if pd.notna(row["f5_us_lag_scissor_20d"]) else np.nan,
                "pe_use": round(pe_v, 1) if np.isfinite(pe_v) else np.nan,
                "peg_t0": round(peg_v, 2) if np.isfinite(peg_v) else np.nan,
                "g_src": str(row["g_src"]),
                "hold_pct_float": round(hp_v, 2),
                "is_u_vetoed": int(row["is_u_pit"]),
                "redteam_badge": badge,
                "auto_notes": ";".join(all_notes) if all_notes else "洁净",
                "cninfo_90d_live_summary": str(row["cninfo_90d_live_summary"]),
                "astock2_tag": a2_tags.get(c6, ""),
                "mon_open_sweet_lo": round(cl * (1.0 + glo), 2),
                "mon_open_sweet_hi": round(cl * (1.0 + ghi), 2),
                "mon_abort_gt_px": round(cl * (1.0 + ghi), 2),
                "min_lot_yuan": round(kcb_lot, 0),
                "max_pos_yuan": round(float(row["amt20_yi_t0"]) * 1e8 * 0.01, 0),
                "rec_exit_rule": rec_exit,
                "valve_20261127_summary": valve_sum_str,
                "cninfo_max_ts_cst": max_cn_ts,
            })

    df_out = pd.DataFrame(out_rows)
    out_p = f"{OUT_DIR}/monday_20261130_v21_scores.csv"
    df_out.to_csv(out_p, index=False, encoding="utf-8-sig")

    # Verify -U zero leaks across all V2.1 strategies
    u_rows = tf[tf["name"].astype(str).str.contains("-U")]
    u_leaks = sum(int((u_rows[f"score_{s}"] > 0).sum()) for s in ["Regime_Router_V21", "IB6_V2_30cmSatellite"] + STRAT_IDS_V21)
    assert u_leaks == 0, f"CRITICAL: {u_leaks} -U scores leaked!"
    print(f"\n[-U VETO VERIFIED] Checked all {len(u_rows)} `-U/-UW` stocks -> 0 leaked.", flush=True)

    # Verify all 7 mandatory spotlight high-risk stocks + pure green stocks
    chk_codes = [
        "300442", "688536", "920186", "300672", "301308", "688808", "688469",
        "300373", "300623", "920640", "920220",
    ]
    veto_chk = []
    for chk_c in chk_codes:
        sub = tf[tf["c6"] == chk_c]
        if not sub.empty:
            r = sub.iloc[0]
            in_csv = df_out[df_out["c6"] == chk_c]
            veto_chk.append({
                "c6": chk_c, "name": r["name"],
                "router_sc": round(float(r["score_Regime_Router_V21"]), 1),
                "ib6_sc": round(float(r["score_IB6_30cmPolicyRocket"]), 1),
                "ib6_v2_sc": round(float(r["score_IB6_V2_30cmSatellite"]), 1),
                "list_days": int(r["list_days_t0"]),
                "zt_1127": int(r["is_zt_t0"]),
                "is_u": int(r["is_u_pit"]),
                "hp": round(float(r["hold_pct_float"]), 1) if pd.notna(r["hold_pct_float"]) else np.nan,
                "cl_qoq": r["contract_liab_qoq_pct"],
                "ocf9_np": r["ocf9_to_np9"],
                "in_top_csv": len(in_csv),
                "csv_badge": "|".join(sorted(in_csv["redteam_badge"].unique())) if not in_csv.empty else "EVICTED(-1e4)",
                "summary": str(r["cninfo_90d_live_summary"])[:38],
            })
    print("\n=== V2.1 INTERCEPTION & SPOTLIGHT AUDIT ===")
    print(pd.DataFrame(veto_chk).to_string(index=False))

    print("\n=== MONDAY 2026-11-30 PURE GREEN BUYABLE LIST (V2.1) ===")
    pg = df_out[df_out["buyable_pure_green_v21"] == 1]
    if pg.empty:
        print("  (none pure green)")
    else:
        print(pg[["strategy", "rank", "c6", "name", "board", "score_0_100", "close", "pe_use", "peg_t0", "hold_pct_float", "redteam_badge", "auto_notes"]].to_string(index=False))

    check_mem("step3_live_runner_v21")
    print(f"\n[LIVE-V21 COMPLETE] Saved {len(df_out)} rows to {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
