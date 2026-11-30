#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
live_scorecard_runner_20261127.py
Runs all 6 Wave 3A Institutional Beta Scorecards on today's 2026-11-27 real close snapshot (5,928 stocks),
enforcing exact astock2 Red-Team Risk Vetoes:
  1) hold_pct_float < 25%
  2) Full 60-180d live CNINFO notice blacklist (unlock/resign/CFO/regulatory/freeze)
  3) 2026Q3 single-quarter GM/deduct-NP QoQ deterioration + 9M OCF quality veto
Plus cross-annotates dual-seat green-light consensus stocks from astock2 red-team audit.
Outputs:
  - monday_20261130_multistrat_scores.csv
  - monday_20261130_top_subsectors.csv
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, re, json, sqlite3, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave3_common import ROOT, DATA_DIR, INST_ROOT, OUT_DIR, CACHE_DIR, W2B_MMAP, W2A_MMAP, C1_FAC_DIR, get_grid_meta, check_mem, rss_mb
from live_feature_builder_20261127 import build_live_20261127_df
from scorecard_definitions import STRAT_IDS, SCORECARD_METADATA, score_day_all_strategies

CROSS_DIR = Path(f"{INST_ROOT}/astock2_track/monday_ib1_cross_audit_20261130")


def validate_live_input_integrity(tf: pd.DataFrame) -> dict:
    """Hard pre-scoring integrity gate: forbid silent NaN->0 fill on corrupt/incomplete snapshots."""
    n_tot = len(tf)
    if n_tot < 5200:
        raise RuntimeError(f"Live input integrity FAIL: total rows {n_tot} < 5200")
    act = tf[(tf["is_tradable"] == 1) & (tf["is_st_live"] == 0) & (tf["list_days_t0"] >= 120)]
    if len(act) < 4000:
        raise RuntimeError(f"Live input integrity FAIL: active mature rows {len(act)} < 4000")
    required_cols = [
        "close", "float_mv_yi", "amt20_yi_t0", "ret_t0", "ret_20d_t0", "c_ma20_t0",
        "sw3_ignit_score", "in_sw3_ret20_rank", "f1_cl_qoq", "f3_gp_yield_pct_3y",
        "f8_neg_ivol_60d", "hold_pct_float",
    ]
    cov = {}
    for col in required_cols:
        if col not in tf.columns:
            raise RuntimeError(f"Live input integrity FAIL: missing required column {col}")
        rate = float(act[col].notna().mean())
        cov[col] = round(rate * 100.0, 2)
        if rate < 0.85:
            raise RuntimeError(f"Live input integrity FAIL: {col} non-null rate {rate*100:.1f}% < 85.0%!")
    print(f"[INTEGRITY-GATE PASS] n_tot={n_tot}, active_mature={len(act)}, min_cov={min(cov.values()):.1f}%", flush=True)
    return cov


def verify_20261126_overlap_parity() -> dict:
    """Verify exact 0.0 diff parity on overlapping day 2026-11-26 between cached backtest scores and scorecard_definitions."""
    meta = get_grid_meta()
    t = meta["T_e"] - 1  # 2026-11-26
    dt = str(meta["dates_ev"][t])
    assert dt == "2026-11-26", f"Expected 2026-11-26, got {dt}"
    i0 = meta["i0_2b"]
    N = meta["N"]
    tickers_2b = meta["tickers_2b"]
    map_2a_to_2b = meta["map_2a_to_2b"]

    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    is_bj = (bt == 2)
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers_2b])
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers_2b])
    is_20_t = is_kcb | is_cyb
    r1 = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0 + t]
    zt_thr = np.where(is_bj, 0.295, np.where(is_20_t, 0.195, 0.095))
    ac_t = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0 + t]
    m20_t = np.load(f"{CACHE_DIR}/ma_20.npy", mmap_mode="r")[t]
    m60_t = np.load(f"{CACHE_DIR}/ma_60.npy", mmap_mode="r")[t]

    def _r2a(fn):
        out = np.full(N, np.nan, dtype=np.float32)
        out[map_2a_to_2b] = np.load(f"{W2A_MMAP}/factors/{fn}.npy", mmap_mode="r")[t]
        return out

    v26 = {
        "tradable_T": np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0 + t],
        "is_st": np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0 + t],
        "is_bj": is_bj,
        "is_20cm": is_20_t,
        "days_listed": np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0 + t],
        "float_mv_yi": np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0 + t],
        "amt20_yi": np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0 + t] / np.float32(1e8),
        "amt20_60_ratio": np.load(f"{CACHE_DIR}/amt20_60_ratio.npy", mmap_mode="r")[t],
        "amt_spike_t0": np.load(f"{CACHE_DIR}/amt_spike_t0.npy", mmap_mode="r")[t],
        "zt_cnt_5d": np.load(f"{CACHE_DIR}/zt_cnt_5d.npy", mmap_mode="r")[t],
        "is_zt_t0": np.nan_to_num(r1, nan=-1.0) >= zt_thr,
        "ret_1d": r1,
        "ret_5d": np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0 + t],
        "ret_20d": np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0 + t],
        "ret_20d_pre": np.load(f"{CACHE_DIR}/ret_20d_pre.npy", mmap_mode="r")[t],
        "c_ma20": np.where((m20_t > 0) & np.isfinite(ac_t), ac_t / m20_t - 1.0, np.nan).astype(np.float32),
        "c_ma60": np.where((m60_t > 0) & np.isfinite(ac_t), ac_t / m60_t - 1.0, np.nan).astype(np.float32),
        "hold_pct_float": np.load(f"{C1_FAC_DIR}/f6_fund_hold_pct_float.npy", mmap_mode="r")[t],
        "f2_reg_tox_120d": np.load(f"{CACHE_DIR}/alt_factors/real_reg_tox_120d.npy", mmap_mode="r")[t],
        "f2_not_unlock_20d": np.load(f"{CACHE_DIR}/alt_factors/f2_not_unlock_20d.npy", mmap_mode="r")[t],
        "f2_not_reduce_60d": np.load(f"{CACHE_DIR}/alt_factors/f2_not_reduce_60d.npy", mmap_mode="r")[t],
        "f2_not_contract_60d": np.zeros(N, dtype=np.float32),
        "f1_ir_prosperity_score_60d": np.load(f"{CACHE_DIR}/alt_factors/f1_ir_prosperity_score_60d.npy", mmap_mode="r")[t],
        "f3_lhb_inst_net_60d_yi": np.load(f"{CACHE_DIR}/alt_factors/f3_lhb_inst_net_60d_yi.npy", mmap_mode="r")[t],
        "not_resign_45d": np.load(f"{CACHE_DIR}/alt_factors/not_resign_45d.npy", mmap_mode="r")[t],
        "f2_trap_gm_collapse_h09": np.load(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy", mmap_mode="r")[t],
        "f2_gm_q_chg_qoq": np.load(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy", mmap_mode="r")[t],
        "f2_ocf_ttm_to_np_ttm": np.load(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy", mmap_mode="r")[t],
        "f1_np_qoq": np.load(f"{C1_FAC_DIR}/f1_np_qoq.npy", mmap_mode="r")[t],
        "f1_cl_qoq": np.load(f"{W2B_MMAP}/factors/f1_cl_qoq.npy", mmap_mode="r")[t],
        "f1_rev_yoy_chg_ytd": np.load(f"{C1_FAC_DIR}/f1_rev_yoy_chg_ytd.npy", mmap_mode="r")[t],
        "f1_rev_q_yoy": np.load(f"{C1_FAC_DIR}/f1_rev_q_yoy.npy", mmap_mode="r")[t],
        "f1_deduct_eps_yoy": np.load(f"{C1_FAC_DIR}/f1_deduct_eps_yoy.npy", mmap_mode="r")[t],
        "f3_gp_yield_pct_3y": np.load(f"{C1_FAC_DIR}/f3_gp_yield_pct_3y.npy", mmap_mode="r")[t],
        "f3_rev_vs_ps_scissor_a03": np.load(f"{C1_FAC_DIR}/f3_rev_vs_ps_scissor_a03.npy", mmap_mode="r")[t],
        "f3_cheap_pb_roe_resid": np.load(f"{C1_FAC_DIR}/f3_cheap_pb_roe_resid.npy", mmap_mode="r")[t],
        "f1_fcf_to_rev_ttm": np.load(f"{W2B_MMAP}/factors/f1_fcf_to_rev_ttm.npy", mmap_mode="r")[t],
        "f4_pre_pos_60d": np.load(f"{C1_FAC_DIR}/f4_pre_pos_60d.npy", mmap_mode="r")[t],
        "f4_rzye_to_amt20": np.load(f"{W2B_MMAP}/factors/f4_rzye_to_amt20.npy", mmap_mode="r")[t],
        "f6_anti_crowd_hp": np.load(f"{C1_FAC_DIR}/f6_anti_crowd_hp.npy", mmap_mode="r")[t],
        "f6_anti_crowd_cnt_qoq": np.load(f"{C1_FAC_DIR}/f6_anti_crowd_cnt_qoq.npy", mmap_mode="r")[t],
        "f6_sw2_combo_x_lag20": np.load(f"{W2B_MMAP}/factors/f6_sw2_combo_x_lag20.npy", mmap_mode="r")[t],
        "sw3_ignit_score": np.load(f"{CACHE_DIR}/sw3_ignit_score.npy", mmap_mode="r")[t],
        "sw2_sector_score": np.load(f"{CACHE_DIR}/sw2_sector_score.npy", mmap_mode="r")[t],
        "in_sw3_ret20_rank": np.load(f"{CACHE_DIR}/in_sw3_ret20_rank.npy", mmap_mode="r")[t],
        "in_sw3_ret5_rank": np.load(f"{CACHE_DIR}/in_sw3_ret5_rank.npy", mmap_mode="r")[t],
        "in_sw3_fmv_rank": np.load(f"{CACHE_DIR}/in_sw3_fmv_rank.npy", mmap_mode="r")[t],
        "us_chain_id": np.load(f"{CACHE_DIR}/us_chain_id.npy", mmap_mode="r")[t],
        "f5_us_lag_scissor_20d": np.load(f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy", mmap_mode="r")[t],
        "f5_us_lag_scissor_60d": np.load(f"{C1_FAC_DIR}/f5_us_lag_scissor_60d.npy", mmap_mode="r")[t],
        "f5_ai_optic_ex20_x_ai": np.load(f"{C1_FAC_DIR}/f5_ai_optic_ex20_x_ai.npy", mmap_mode="r")[t],
        "f8_neg_ivol_60d": _r2a("f8_neg_ivol_60d"),
        "f2_no_climax_ratio_120d": _r2a("f2_no_climax_ratio_120d"),
        "f2_no_climax_ratio_20d": _r2a("f2_no_climax_ratio_20d"),
        "f2_ret_vol_corr_20d": _r2a("f2_ret_vol_corr_20d"),
        "f10_wave2_ma30_dry_combo": _r2a("f10_wave2_ma30_dry_combo"),
        "f7_chip_conc_250d": _r2a("f7_chip_conc_250d"),
        "f9_l2_diffusion_lag_40d": _r2a("f9_l2_diffusion_lag_40d"),
    }
    _, full_live_engine = score_day_all_strategies(v26, top_k=30, use_cninfo_gates=False)
    diffs = {}
    for sid in STRAT_IDS:
        bt_row = np.load(f"{CACHE_DIR}/scores/{sid}_mat.npy", mmap_mode="r")[t]
        dmax = float(np.max(np.abs(bt_row - full_live_engine[sid])))
        diffs[sid] = dmax
        assert dmax == 0.0, f"Overlap parity mismatch on {sid} @ 2026-11-26: max_diff={dmax}"
    print(f"[PARITY-CHECK 2026-11-26 PASS] max_abs_diff across all 6 strategies = {max(diffs.values()):.6f}", flush=True)
    return diffs


def load_live_cninfo_forensics(codes: list[str]) -> dict[str, dict]:
    """Combine SQLite cninfo_notices_5y_pit.db (mode=ro, <= 2026-11-27 15:30) + live /tmp CNINFO feeds."""
    by_code: dict[str, list[tuple[str, str]]] = {c: [] for c in codes}
    code_set = set(codes)

    db_path = Path(DATA_DIR) / "cninfo_notices_5y_pit.db"
    if db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT sec_code, pub_datetime_cst, title FROM notices "
            "WHERE pub_datetime_cst >= '2026-05-27' AND pub_datetime_cst <= '2026-11-27 15:30:00'"
        ).fetchall()
        conn.close()
        for sc, ts, title in rows:
            c6 = str(sc).zfill(6)
            if c6 in code_set and title:
                by_code[c6].append((str(ts)[:10], str(title).strip()))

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
                by_code[cur].append((ts.strip()[:10], title.strip()))

    for jp in (Path("/tmp/cninfo_1127_szse.json"), Path("/tmp/cninfo_1127_sse.json")):
        if not jp.exists():
            continue
        try:
            for a in json.loads(jp.read_text(encoding="utf-8")):
                c = str(a.get("secCode", "")).zfill(6)
                t = str(a.get("announcementTitle", "")).strip()
                if c in code_set and t:
                    by_code[c].append(("2026-11-27", t))
        except Exception:
            pass

    out = {}
    for c6 in codes:
        recs = sorted(set(by_code[c6]), reverse=True)
        recs_120d = [(d, t) for d, t in recs if d >= "2026-07-30"]
        recs_180d = [(d, t) for d, t in recs if d >= "2026-05-27"]

        red_plans = sorted([
            d for d, t in recs_180d
            if re.search(r"减持.*(预披露|计划公告|拟减持)", t)
            and not re.search(r"终止|结果|实施情况|实施完毕|完成|回购股份集中竞价减持|不减持", t)
        ])
        red_done = sorted([
            d for d, t in recs_180d
            if re.search(r"减持.*(完成|实施完毕|实施情况|结果|届满|终止)|自愿承诺.*不减持", t)
        ])
        active_red = bool(red_plans and (not red_done or red_plans[-1] >= red_done[-1]))
        ipo_unlock_120d = [f"{d}:{t[:28]}" for d, t in recs_120d if re.search(r"首次公开发行.*(限售|网下配售).*上市流通|首次公开发行部分限售股", t)]
        unlock_120d = [f"{d}:{t[:28]}" for d, t in recs_120d if re.search(r"(限售股.*上市流通|解除限售)", t) and not re.search(r"股权激励|限制性股票.*归属", t)]
        real_tox = [f"{d}:{t[:28]}" for d, t in recs_180d if re.search(r"立案|行政处罚|警示函|通报批评|行政监管措施|退市风险|轮候冻结", t)]
        resign_120d = [f"{d}:{t[:28]}" for d, t in recs_120d if re.search(r"(总经理|副总经理|财务负责人|财务总监|内审负责人).*(辞职|辞任|变更)", t)]
        pledge_120d = [f"{d}:{t[:24]}" for d, t in recs_120d if re.search(r"质押", t) and not re.search(r"^关于.*解除质押的公告$", t)]
        dilution_120d = [f"{d}:{t[:24]}" for d, t in recs_120d if re.search(r"向特定对象发行|发行股份.*购买|H股|境外上市外资股", t)]

        flags = []
        if active_red:
            flags.append(f"减持计划({red_plans[-1]})")
        if ipo_unlock_120d:
            flags.append(f"120d首发解禁({ipo_unlock_120d[0][:10]})")
        elif unlock_120d:
            flags.append(f"120d解禁({unlock_120d[0][:10]})")
        if real_tox:
            flags.append(f"监管/冻结({real_tox[0][:20]})")
        if resign_120d:
            flags.append(f"120d关键高管变动({resign_120d[0][:22]})")
        if pledge_120d:
            flags.append(f"120d质押({pledge_120d[0][:10]})")
        if dilution_120d:
            flags.append(f"定增/H股({dilution_120d[0][:10]})")

        veto_unlock = bool(ipo_unlock_120d or unlock_120d)
        veto_tox = bool(real_tox)
        veto_resign = bool(resign_120d)

        out[c6] = {
            "active_red": int(active_red),
            "veto_unlock": int(veto_unlock),
            "veto_tox": int(veto_tox),
            "veto_resign": int(veto_resign),
            "has_pledge": int(bool(pledge_120d)),
            "has_dilution": int(bool(dilution_120d)),
            "summary": "; ".join(flags) if flags else "近120日零减持/解禁/监管/辞任(洁净)",
        }
    return out


def compute_q3_2026_single_quarter(codes: list[str]) -> pd.DataFrame:
    """Exact single-quarter Q2->Q3 deduct-NP QoQ, GM QoQ pp, and 9M OCF/NP."""
    st = pd.read_parquet(
        f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet",
        columns=[
            "code", "report_date", "NOTICE_DATE",
            "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST",
            "DEDUCT_PARENT_NETPROFIT", "PARENT_NETPROFIT", "NETCASH_OPERATE",
        ],
        filters=[("report_date", ">=", "2025-03-31")],
    )
    st["c6"] = st["code"].astype(str).str[-6:]
    st = st[st["c6"].isin(set(codes))].sort_values(["c6", "report_date", "NOTICE_DATE"]).drop_duplicates(["c6", "report_date"], keep="last")

    piv = {}
    for col in ["TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST", "DEDUCT_PARENT_NETPROFIT", "PARENT_NETPROFIT", "NETCASH_OPERATE"]:
        piv[col] = st.pivot(index="c6", columns="report_date", values=col)

    rows = []
    for c in codes:
        def g(col, rd):
            p = piv[col]
            if c in p.index and rd in p.columns:
                v = p.loc[c, rd]
                return float(v) if pd.notna(v) else np.nan
            return np.nan

        r25_6, r25_9 = g("TOTAL_OPERATE_INCOME", "2025-06-30"), g("TOTAL_OPERATE_INCOME", "2025-09-30")
        r26_6, r26_9 = g("TOTAL_OPERATE_INCOME", "2026-06-30"), g("TOTAL_OPERATE_INCOME", "2026-09-30")
        q3_rev_yy = ((r26_9 - r26_6) / (r25_9 - r25_6) - 1.0) * 100.0 if pd.notna(r26_9) and pd.notna(r26_6) and pd.notna(r25_9) and pd.notna(r25_6) and (r25_9 - r25_6) > 0 else np.nan

        d1, d2c, d3c = g("DEDUCT_PARENT_NETPROFIT", "2026-03-31"), g("DEDUCT_PARENT_NETPROFIT", "2026-06-30"), g("DEDUCT_PARENT_NETPROFIT", "2026-09-30")
        d2 = d2c - d1 if pd.notna(d2c) and pd.notna(d1) else np.nan
        d3 = d3c - d2c if pd.notna(d3c) and pd.notna(d2c) else np.nan
        d3_qq = ((d3 / abs(d2)) - 1.0) * 100.0 if pd.notna(d2) and abs(d2) > 1e5 and pd.notna(d3) else np.nan

        oc1, oc2c, oc3c = g("OPERATE_COST", "2026-03-31"), g("OPERATE_COST", "2026-06-30"), g("OPERATE_COST", "2026-09-30")
        op1, op2c, op3c = g("OPERATE_INCOME", "2026-03-31"), g("OPERATE_INCOME", "2026-06-30"), g("OPERATE_INCOME", "2026-09-30")
        oc2, op2 = oc2c - oc1, op2c - op1
        oc3, op3 = oc3c - oc2c, op3c - op2c
        gm2 = (1.0 - oc2 / op2) * 100.0 if pd.notna(op2) and op2 > 0 and pd.notna(oc2) else np.nan
        gm3 = (1.0 - oc3 / op3) * 100.0 if pd.notna(op3) and op3 > 0 and pd.notna(oc3) else np.nan
        gm_qq = gm3 - gm2 if pd.notna(gm3) and pd.notna(gm2) else np.nan

        ocf9, np9 = g("NETCASH_OPERATE", "2026-09-30"), g("PARENT_NETPROFIT", "2026-09-30")
        ocf9_np = ocf9 / np9 if pd.notna(ocf9) and pd.notna(np9) and abs(np9) > 1e5 else np.nan
        rows.append({
            "c6": c,
            "q3_rev_yoy_pct": round(q3_rev_yy, 1) if pd.notna(q3_rev_yy) else np.nan,
            "q3_ded_np_qoq_pct": round(d3_qq, 1) if pd.notna(d3_qq) else np.nan,
            "gm_q3_pct": round(gm3, 1) if pd.notna(gm3) else np.nan,
            "gm_q3_qoq_pp": round(gm_qq, 1) if pd.notna(gm_qq) else np.nan,
            "ocf_9m_yi": round(ocf9 / 1e8, 2) if pd.notna(ocf9) else np.nan,
            "ocf9_to_np9": round(ocf9_np, 2) if pd.notna(ocf9_np) else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    verify_20261126_overlap_parity()
    tf, agg_sw2, agg_sw3 = build_live_20261127_df()
    validate_live_input_integrity(tf)
    all_codes = tf["c6"].tolist()

    # Save Top 15 SW3 sub-industries & SW2 sectors on 2026-11-27 close
    agg3_out = agg_sw3.sort_values("sw3_ignit_score", ascending=False).reset_index()
    agg3_out["sw3_rank"] = np.arange(1, len(agg3_out) + 1)
    agg3_out.head(25).to_csv(f"{OUT_DIR}/monday_20261130_top_subsectors.csv", index=False, encoding="utf-8-sig")

    # Apply live CNINFO forensic & Q3 single-quarter audit across active market BEFORE scoring
    print("[LIVE-RUNNER] Running live CNINFO 6m forensic + Q3 single-quarter audit...", flush=True)
    live_cninfo = load_live_cninfo_forensics(all_codes)
    q3_df = compute_q3_2026_single_quarter(all_codes)
    tf = tf.merge(q3_df, on="c6", how="left")

    tf["live_veto_unlock"] = [live_cninfo[c]["veto_unlock"] for c in tf["c6"]]
    tf["live_veto_tox"] = [live_cninfo[c]["veto_tox"] for c in tf["c6"]]
    tf["live_veto_resign"] = [live_cninfo[c]["veto_resign"] for c in tf["c6"]]
    tf["live_active_red"] = [live_cninfo[c]["active_red"] for c in tf["c6"]]
    tf["cninfo_90d_live_summary"] = [live_cninfo[c]["summary"] for c in tf["c6"]]

    # Inject live CNINFO + live Q3 deterioration into unified scorecard vector dict `v`
    v = {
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
        "hold_pct_float": tf["hold_pct_float"].to_numpy(dtype=np.float32),
        "f2_reg_tox_120d": np.maximum(tf["real_reg_tox_120d"].fillna(0).to_numpy(), tf["live_veto_tox"].to_numpy()).astype(np.float32),
        "f2_not_unlock_20d": np.maximum(tf["f2_not_unlock_20d"].fillna(0).to_numpy(), tf["live_veto_unlock"].to_numpy()).astype(np.float32),
        "f2_not_reduce_60d": np.maximum(tf["f2_not_reduce_60d"].fillna(0).to_numpy(), tf["live_active_red"].to_numpy()).astype(np.float32),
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
    }

    cands, fulls = score_day_all_strategies(v, top_k=20, use_cninfo_gates=True)
    for sid in STRAT_IDS:
        tf[f"score_{sid}"] = fulls[sid]

    # Cross-annotate with astock2 red-team files
    a2_lights, a2_tags, a2_scores = {}, {}, {}
    p_rt = CROSS_DIR / "astock_top10_forensic_redteam.csv"
    p_t15 = CROSS_DIR / "astock2_monday_top15.csv"
    p_bj = CROSS_DIR / "astock2_monday_30cm_watch.csv"
    if p_rt.exists():
        d_rt = pd.read_csv(p_rt, dtype={"c6": str})
        for _, r in d_rt.iterrows():
            c = str(r["c6"]).zfill(6)
            a2_lights[c] = str(r["forensic_light"])
            a2_tags[c] = str(r.get("verdict_headline", ""))
    if p_t15.exists():
        d_t15 = pd.read_csv(p_t15, dtype={"c6": str})
        for _, r in d_t15.iterrows():
            c = str(r["c6"]).zfill(6)
            a2_lights[c] = str(r["forensic_light"])
            a2_scores[c] = float(r.get("a2_surge_score", np.nan))
            a2_tags[c] = str(r.get("resonance_tag", ""))
    if p_bj.exists():
        d_bj = pd.read_csv(p_bj, dtype={"c6": str})
        for _, r in d_bj.iterrows():
            c = str(r["c6"]).zfill(6)
            a2_lights.setdefault(c, str(r["forensic_light"]))
            a2_scores.setdefault(c, float(r.get("a2_surge_score", np.nan)))

    # Collect Top 12 picks per strategy (Monday 2026-11-30 battle sheet)
    out_rows = []
    for sid in STRAT_IDS:
        glo, ghi = SCORECARD_METADATA[sid]["gap_gate"]
        cols, scs = cands[sid]
        for rk, (idx, sc) in enumerate(zip(cols[:12], scs[:12]), 1):
            row = tf.iloc[int(idx)]
            c6 = str(row["c6"]).zfill(6)
            cl = float(row["close"])
            # Clean forensic badge combining automated gates + astock2 cross-audit
            flags_auto = []
            if float(row.get("ocf9_to_np9") if pd.notna(row.get("ocf9_to_np9")) else 1.0) < 0.0:
                flags_auto.append("9M_OCF负")
            if int(row.get("live_active_red", 0)) > 0:
                flags_auto.append("减持期")
            if int(live_cninfo[c6]["has_dilution"]) > 0:
                flags_auto.append("定增/H股稀释")
            if int(live_cninfo[c6]["has_pledge"]) > 0:
                flags_auto.append("质押")
            if int(row.get("is_zt_t0", 0)) == 1:
                flags_auto.append("今日已涨停")
            auto_light = "YELLOW" if flags_auto else "GREEN"
            a2_l = a2_lights.get(c6, "")
            dual_badge = f"双席GREEN共振" if (auto_light == "GREEN" and a2_l == "GREEN") else (a2_l or auto_light)

            out_rows.append({
                "strategy": sid,
                "rank": rk,
                "score_0_100": round(float(sc), 2),
                "c6": c6,
                "name": str(row["name"]),
                "board": "30cm_BJ" if row["is_bj"] == 1 else ("20cm" if row["is_20cm"] == 1 else "10cm"),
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
                "rev_yoy": round(float(row["rev_yoy"]), 1) if pd.notna(row["rev_yoy"]) else np.nan,
                "q3_ded_np_qoq": row["q3_ded_np_qoq_pct"],
                "gm_q3_qoq_pp": row["gm_q3_qoq_pp"],
                "ocf9_to_np9": row["ocf9_to_np9"],
                "f1_cl_qoq": round(float(row["f1_cl_qoq"]), 3) if pd.notna(row["f1_cl_qoq"]) else np.nan,
                "us_lag_20d": round(float(row["f5_us_lag_scissor_20d"] * 100.0), 1) if pd.notna(row["f5_us_lag_scissor_20d"]) else np.nan,
                "pe_use": round(float(row["pe_use"]), 1) if pd.notna(row["pe_use"]) else np.nan,
                "peg_t0": round(float(row["peg_t0"]), 2) if pd.notna(row["peg_t0"]) else np.nan,
                "g_src": str(row["g_src"]),
                "hold_pct_float": round(float(row["hold_pct_float"]), 2) if pd.notna(row["hold_pct_float"]) else 0.0,
                "redteam_badge": dual_badge,
                "auto_notes": ";".join(flags_auto) if flags_auto else "洁净",
                "cninfo_90d_live_summary": str(row["cninfo_90d_live_summary"]),
                "astock2_tag": a2_tags.get(c6, ""),
                "mon_open_sweet_lo": round(cl * (1.0 + glo), 2),
                "mon_open_sweet_hi": round(cl * (1.0 + ghi), 2),
                "mon_abort_gt_px": round(cl * (1.0 + ghi + 0.02), 2),
                "min_lot_yuan": round(cl * (200.0 if int(row["is_kcb"]) == 1 else 100.0), 0),
                "max_pos_yuan": round(float(row["amt20_yi_t0"]) * 1e8 * 0.01, 0),
                "rec_exit_rule": SCORECARD_METADATA[sid]["preferred_exit"],
            })

    df_live = pd.DataFrame(out_rows)
    df_live.to_csv(f"{OUT_DIR}/monday_20261130_multistrat_scores.csv", index=False, encoding="utf-8-sig")

    # Verify explicitly whether notorious red-team vetoes were blocked!
    veto_check = []
    for chk_c in ["301308", "688808", "688469", "300672", "300373", "300811", "300623", "688536", "688766", "920045", "920493"]:
        sub = tf[tf["c6"] == chk_c]
        if not sub.empty:
            r = sub.iloc[0]
            veto_check.append({
                "c6": chk_c, "name": r["name"],
                "ib1_sc": round(float(r["score_IB1_PolicySurge"]), 1),
                "ib2_sc": round(float(r["score_IB2_MainTrend"]), 1),
                "ib3_sc": round(float(r["score_IB3_SubBetaRotation"]), 1),
                "hp_float": round(float(r["hold_pct_float"]), 2) if pd.notna(r["hold_pct_float"]) else 0.0,
                "unlock_v": int(r["live_veto_unlock"]),
                "resign_v": int(r["live_veto_resign"]),
                "real_tox": float(r["real_reg_tox_120d"]) if pd.notna(r["real_reg_tox_120d"]) else 0.0,
                "gm_qoq": r["gm_q3_qoq_pp"],
                "ocf9_np": r["ocf9_to_np9"],
                "summary": r["cninfo_90d_live_summary"],
            })
    print("\n=== RED-TEAM INTERCEPTION & CONSENSUS VERIFICATION ===")
    print(pd.DataFrame(veto_check).to_string(index=False))
    print(f"\n[LIVE-RUNNER COMPLETE] Saved {len(df_live)} rows to monday_20261130_multistrat_scores.csv in {time.time()-t0:.1f}s | RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
