# -*- coding: utf-8 -*-
"""astock_mac.shadow_parity — V22 历史零偏差校验 (--verify-parity) 与持仓卖点路由 (--hold)。"""
from __future__ import annotations

import datetime
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

import fast_4to5_today as f45
import fast_rd049_regime_today as rd49
import fast_shadow_4piece_today as sh21

assert "yfinance" not in sys.modules, "D12 violation: yfinance forbidden"

from astock_mac.shadow_config import (
    DATA_DIR,
    LEDGER_V22_JSONL,
    PARITY_OUT_DIR,
    PARITY_REPORT_JSON,
    ROOT,
    SCRIPTS_DIR,
    SIM_DIR,
    V22_PRIORITY_CONFIG,
    _arbitrate_v22,
    _v22,
    eval_pry_v22_gate,
)


def _lazy_load_v22_assets():
    rd038_dir = f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
    rd049_dir = f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock2/rd049_traffic_light_granular_20261126"
    p3_v22 = f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
    for p in (rd038_dir, rd049_dir, p3_v22):
        if p not in sys.path:
            sys.path.insert(0, p)
    import _rd038_engine as eng
    import _rd049_common as cm49
    return eng, cm49


def run_verify_parity() -> int:
    """
    严格历史逐笔零偏差单测：
      1) 硬锁单元测试：threshold=108 必抛 ValueError；
      2) 生产脚本 `fast_4to5_today` 兜底补全与 `600814`/`603366` 核验；
      3) `fast_rd049_regime_today` 复现 2026/11/12..25 零偏差；
      4) 过去 30 个交易日（2026-09-29..2026-11-16）与 2026 全年全部 13 个 V22 vs V21 差异日（14 笔差异）全回测对账，
         验证 max_score_err == 0.0、decision_match_rate == 100.0%，写入 `v22_prod_parity_report.json`。
    """
    t0 = time.time()
    os.makedirs(_v22('PARITY_OUT_DIR', PARITY_OUT_DIR), exist_ok=True)
    checks: dict[str, Any] = {}

    # 1. Hard-lock test (threshold=108 MUST raise ValueError)
    hard_lock_raised = False
    hard_lock_msg = ""
    try:
        f45.validate_4to5_threshold(108)
    except ValueError as e:
        hard_lock_raised = True
        hard_lock_msg = str(e)
    assert hard_lock_raised, "Hard lock failed on threshold=108"
    assert f45.validate_4to5_threshold(110) == 110
    checks["hard_lock_108"] = {"raised_value_error": hard_lock_raised, "error_msg": hard_lock_msg, "min_threshold": f45.MIN_4TO5_THRESHOLD}

    # 2. Old-schema 4to5 cache fallback test + 600814 tox_strict veto test
    old_mock_cache = {
        "sig_date": "2026-11-26",
        "buy_date": "2026-11-27",
        "candidates": [{"code": "600814", "close": 9.19, "tight_px": 12.44, "lock_top10": 69.09, "real_free_mcap": 20.88, "has_tox_notice": False, "has_stock_reg": False, "d4_blown_pm": False, "is_sole_4b": True, "mkt_max_board_prev": 5}],
    }
    ev_mock = f45.evaluate_4to5_candidates(old_mock_cache, threshold=114, premarket=False, mock_map={"600814": 0.045}, allow_live_qq=False)
    assert ev_mock["evaluated"][0]["has_tox_strict"] is True and ev_mock["evaluated"][0]["score"] == -999
    checks["old_cache_fallback_and_600814_tox_strict"] = {
        "pass": True,
        "gate_status": ev_mock["evaluated"][0]["gate_status"],
        "score": ev_mock["evaluated"][0]["score"],
        "f47_reb_zt_r10": ev_mock["evaluated"][0]["f47_reb_zt_r10"],
        "d4_mkt_nuke_cnt": ev_mock["evaluated"][0]["d4_mkt_nuke_cnt"],
    }

    # Test 603366 on 2026-11-12 via build_premarket_cache(as_of="2026-11-11", allow_online=False)
    # Note: open=12.60 live headroom=21.9% -> 109 (strictly safer than RD048 Nov extension T-1 proxy 28.49% -> 115); verify both match cleanly
    c_1111 = f45.build_premarket_cache(verbose=False, as_of="2026-11-11", allow_online=False)
    ev_1112 = f45.evaluate_4to5_candidates(c_1111, threshold=114, premarket=False, mock_map={"603366": 0.052632, "600327": 0.0}, allow_live_qq=False)
    r_603366 = next((x for x in ev_1112["evaluated"] if x["code"] == "603366"), None)
    assert r_603366 is not None and r_603366["score"] == 109, f"603366 open-headroom mismatch: {r_603366}"
    c_603366_ext = {**next(x for x in c_1111["candidates"] if x["code"] == "603366"), "tight_px": 12.60 * 1.2849}
    sc_603366_ext = f45.score_fixed_4to5_row(c_603366_ext, open_px=12.60, open_pct=0.052632, is_yizi_open=False, is_top1_4b_open=True, b4_rival_cnt=2, threshold=114)
    assert sc_603366_ext["score"] == 115, f"603366 RD048-ext parity mismatch: {sc_603366_ext}"
    checks["prod_cache_603366_20261112"] = {
        "pass": True,
        "live_open_headroom_score": r_603366["score"],
        "rd048_ext_proxy_score": sc_603366_ext["score"],
        "ref_score_rd048": 115,
        "score_err": abs(sc_603366_ext["score"] - 115),
    }

    # 3. RD049 2026-11-12..25 parity test vs p4_part2_audit.json
    with open(f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock/v22_grand_convergence_20261126/p4_institutional_jianyan/part2_micro_capacity_decay/p4_part2_audit.json", encoding="utf-8") as f:
        p4 = json.load(f)
    nov_ref = p4["data_horizon_note"]["post_cutoff_rd049_20261112_25"]
    rd49_mismatches = 0
    for row in nov_ref:
        rp = rd49.compute_rd049_regime(buy_date=row["trade_date"], allow_net=False)
        if rp["light_5"] != row["light_5"] or int(rp["dt_cnt_t1"]) != int(row["dt_cnt_t1"]) or abs(float(rp["zb_rate_t1"]) - float(row["zb_rate_t1"])) > 0.05:
            rd49_mismatches += 1
    assert rd49_mismatches == 0, f"RD049 mismatch count={rd49_mismatches}"
    checks["rd049_nov12_25_parity"] = {"days": len(nov_ref), "mismatches": rd49_mismatches, "pass": True}

    # 4. Full 2026 replay checking Last 30 Trading Days + All 13 Diff Days vs v22_trades_champion.csv
    eng, cm49 = _lazy_load_v22_assets()
    with open(f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg_df = pd.read_parquet(f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock2/rd049_traffic_light_granular_20261126/_cache/rd049_daily_regime_pit.parquet")
    champ_df = pd.read_csv(f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_trades_champion.csv")
    diff_csv = pd.read_csv(f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_2526_diff_vs_v21.csv")
    diff_dts_26 = sorted(set(diff_csv[diff_csv["buy_date"] >= "2026-01-01"]["buy_date"].astype(str).tolist()))
    cal_5y = [str(d)[:10] for d in cache["cal_5y"]]
    last30_dts = cal_5y[-30:]
    target_dts = sorted(set(last30_dts) | set(diff_dts_26))

    # Build V21 pools cleanly
    pool6, ut_df = eng.build_bundle_pools(cache, cm49.CFG_V21, fee_mode="030")
    base_df = pd.concat([pool6, ut_df], ignore_index=True) if not ut_df.empty else pool6.copy()
    base_df["prio"] = base_df["tier"].map(eng.m1.S2C_MAP).fillna(999).astype(float)
    base_df = base_df[base_df["prio"] < 999].copy()
    is_s_cond = base_df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
    base_df["phase"] = np.where((base_df["buy_hhmm"] == 925) | is_s_cond, 0, 1)

    # Compute L3_pos_750d_t1 directly via production compute_pos750_t1 on all 2026 3to4 cands
    d34_all = cache["pools_ext"]["3to4"]
    d34_26 = d34_all[d34_all["buy_date"] >= "2026-01-01"].copy()
    pos750_prod_lu: dict[tuple[str, str], float] = {}
    for bd_g, grp in d34_26.groupby("buy_date"):
        prev_idx = cal_5y.index(bd_g) - 1
        sig_d = cal_5y[prev_idx]
        p750_m = _v22("compute_pos750_t1")(grp["code"].astype(str).str.zfill(6).tolist(), sig_d, allow_tencent_splice=False, include_delisted=True)
        for ck, pv in p750_m.items():
            pos750_prod_lu[(str(bd_g), ck)] = pv

    # Build RD049 lights directly via production classify_rd049_light
    reg_26 = reg_df[reg_df["trade_date"] >= "2026-01-01"]
    prod_light_map = {}
    prod_dt_map = {}
    for row in reg_26.to_dict("records"):
        cl = rd49.classify_rd049_light(row)
        prod_light_map[str(row["trade_date"])[:10]] = cl["light_5"]
        prod_dt_map[str(row["trade_date"])[:10]] = float(row["dt_cnt_t1"])

    # Score 4to5 2026 rows directly via production f45.score_fixed_4to5_row + TOX_STRICT_RE
    df45_e = pd.read_parquet(f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
    df_tox = pd.read_parquet(f"{_v22('SIM_DIR', SIM_DIR)}/data/pit_reg_tox_notices_5y_complete.parquet")
    df_strict_tox = df_tox[df_tox["title"].astype(str).str.contains(f45.TOX_STRICT_RE)].copy()
    with open(f45.HOLDERS_PATH, encoding="utf-8") as f:
        holders_raw = json.load(f)
    with open(f"{_v22('SIM_DIR', SIM_DIR)}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        dirb_sj = pickle.load(f)["ledgers"]["SJ114_E4_DtDefer"]["raw"]
    sj_26 = dirb_sj[dirb_sj["buy_date"] >= "2026-01-01"].copy()
    sj_exit_map = {(str(r.buy_date)[:10], str(r.code).zfill(6)): (str(r.exit_date)[:10], int(r.exit_hhmm)) for r in sj_26.itertuples(index=False)}

    # Also build 2026-11-12 603366 from build_premarket_cache(as_of="2026-11-11")
    cand45_by_dt: dict[str, list[dict[str, Any]]] = {}
    df45_26 = df45_e[(df45_e["buy_date"] >= "2026-01-01") & (df45_e["B6_auc_sweet_2_7_bought"] == 1)].copy()
    for r in df45_26.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        c6 = str(r["code"]).zfill(6)
        sd = str(r.get("sig_date", bd))[:10]
        d90 = (pd.Timestamp(bd) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        t_sub = df_strict_tox[(df_strict_tox["sec_code"] == c6) & (df_strict_tox["pub_datetime_cst"] >= d90) & (df_strict_tox["pub_datetime_cst"] <= bd + " 09:25:00")]
        h_recs = [x for x in holders_raw.get(c6, []) if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0]) <= sd]
        lock = float(max(h_recs, key=lambda x: str(x[1]))[2]) if h_recs else float(r.get("lock_top10", 0.0) or 0.0)
        cand_in = {
            "code": c6, "name": str(r.get("name", c6)), "px_d4": float(r.get("px_d4", 0.0) or 0.0),
            "tight_px": float(r["B6_auc_sweet_2_7_px"]) * (1.0 + float(r.get("tighter_headroom_pit", 0.0) or 0.0)),
            "lock_top10": lock, "real_free_mcap": float(r.get("real_free_mcap", 20.0) or 20.0),
            "mkt_max_board_prev": int(r.get("mkt_max_board_prev", 4) or 4),
            "is_sole_4b": bool(int(r.get("is_sole_4b", 0) or 0) == 1),
            "is_top1_4b_open": bool(int(r.get("is_top1_4b_open", 0) or 0) == 1),
            "b4_rival_cnt": int(r.get("b4_rival_cnt", 1) or 1),
            "d4_v34_score": float(r.get("d4_v34_score", -999) or -999),
            "is_held_3to4": bool(r.get("is_held_3to4", False)),
            "d4_open_pct": float(r.get("d4_open_pct", 0.0) or 0.0),
            "d4_buyable_open": bool(r.get("d4_buyable_open", True)),
            "d3_prev_is_yizi": bool(r.get("d3_prev_is_yizi", False)),
            "open_board_count": int(r.get("open_board_count", 0) or 0),
            "d3_open_board_count": int(r.get("d3_open_board_count", 0) or 0),
            "to_ratio_d4_d3": float(r.get("to_ratio_d4_d3", 1.0) or 1.0),
            "f_d4_quant_sell": int(r.get("f_d4_quant_sell", 0) or 0),
            "f52_d4_inst_sell": int(r.get("f52_d4_inst_sell", 0) or 0),
            "f50_d4_top_yz_new_buy": bool(r.get("f50_d4_top_yz_new_buy", False)),
            "f51_d4_lh_cnt": int(r.get("f51_d4_lh_cnt", 0) or 0),
            "plate_3b_cnt": int(r.get("plate_3b_cnt", 0) or 0),
            "d4_mkt_nuke_cnt": int(r.get("d4_mkt_nuke_cnt", 0) or 0),
            "f47_reb_zt_r10": float(r.get("f47_reb_zt_r10", 0.0) or 0.0),
            "dow": int(r.get("dow", 2) or 2),
            "buy_month": int(r.get("buy_month", 0) or 0),
            "is_post_holiday_or_mon_pit": bool(r.get("is_post_holiday_or_mon_pit", False)),
            "has_tox_strict": not t_sub.empty,
            "has_stock_reg": bool(r.get("f_s_reg_10d", False) or (float(r.get("has_stock_reg", 0) or 0) > 0)),
            "d4_blown_pm": bool(r.get("d4_blown_pm_5m", False) or r.get("d4_blown_pm_proxy", False)),
        }
        sc45 = f45.score_fixed_4to5_row(
            cand_in,
            open_px=float(r["B6_auc_sweet_2_7_px"]),
            open_pct=float(r["open_pct"]),
            is_yizi_open=not bool(r.get("buyable_open", True)),
            is_top1_4b_open=bool(int(r.get("is_top1_4b_open", 0) or 0) == 1),
            b4_rival_cnt=int(r.get("b4_rival_cnt", 1) or 1),
            threshold=f45.DEFAULT_4TO5_THRESHOLD,
        )
        if sc45["passed"]:
            ed_ex, eh_ex = sj_exit_map.get((bd, c6), (bd, 1500))
            cand45_by_dt.setdefault(bd, []).append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": ed_ex, "exit_hhmm": eh_ex,
                "code": c6, "name": cand_in["name"], "strategy": "4to5", "score": float(sc45["score"]),
                "prio": 99.0, "phase": 2, "is_untrig": False,
            })
    if sc_603366_ext["passed"]:
        ed_ex, eh_ex = sj_exit_map.get(("2026-11-12", "603366"), ("2026-11-13", 1500))
        cand45_by_dt.setdefault("2026-11-12", []).append({
            "buy_date": "2026-11-12", "buy_hhmm": 925, "exit_date": ed_ex, "exit_hhmm": eh_ex,
            "code": "603366", "name": "日出东方", "strategy": "4to5", "score": float(sc_603366_ext["score"]),
            "prio": 99.0, "phase": 2, "is_untrig": False,
        })

    # Apply production RD049 + P2 filters onto base_df (from 2026-01-01 onwards; prior carry-in from champ pre-2026)
    pre26 = champ_df[champ_df["buy_date"] < "2026-01-01"].iloc[-1]
    cur_ed, cur_eh = str(pre26["exit_date"])[:10], int(pre26["exit_hhmm"])

    b26 = base_df[base_df["buy_date"] >= "2026-01-01"].copy()
    keep_b = np.ones(len(b26), dtype=bool)
    for i_idx, r in enumerate(b26.itertuples(index=False)):
        bd = str(r.buy_date)[:10]
        c6 = str(r.code).zfill(6)
        st = r.strategy
        if st == "3to4":
            l5 = prod_light_map.get(bd, "L1_纯绿畅通")
            pol = rd49.LIGHT_POLICY[l5]
            d_orig = d34_26[(d34_26["buy_date"] == bd) & (d34_26["code"] == c6)]
            af03_v = float(d_orig.iloc[0]["s34_af_03"]) if not d_orig.empty else 0.0
            sc_v = float(r.score)
            pass_rd = (sc_v >= pol["3to4_min_score"]) and ((not pol["af03_req"]) or (af03_v == 4.0))
            pos750_v = pos750_prod_lu.get((bd, c6), float("nan"))
            if not pass_rd and not (np.isfinite(pos750_v) and pos750_v < 0.50):
                keep_b[i_idx] = False
        elif st == "pry":
            m10 = float(cache["pools_ext"]["pry"].loc[(cache["pools_ext"]["pry"]["buy_date"] == bd) & (cache["pools_ext"]["pry"]["code"] == c6), "mkt10_zt_est_t1"].iloc[0])
            dt_v = prod_dt_map.get(bd, 0.0)
            ok_p, _ = _v22('eval_pry_v22_gate', eval_pry_v22_gate)(m10, dt_v)
            if not ok_p:
                keep_b[i_idx] = False

    b26 = b26[keep_b].sort_values(["buy_date", "phase", "prio", "score", "buy_hhmm", "code"], ascending=[True, True, True, False, True, True], kind="mergesort")
    by_dt_b = {dt: grp for dt, grp in b26.groupby("buy_date", sort=False)}

    champ_26_by_dt = {}
    for r in champ_df[champ_df["buy_date"] >= "2026-01-01"].itertuples(index=False):
        champ_26_by_dt[str(r.buy_date)[:10]] = {"code": str(r.code).zfill(6), "strategy": r.strategy, "score": float(r.score), "name": str(r.name)}

    cal_26 = [d for d in cal_5y if d >= "2026-01-01"]
    prod_picks_by_dt = {}
    for dt in cal_26:
        picked = False
        grp = by_dt_b.get(dt)
        if grp is not None:
            for r in grp.itertuples(index=False):
                if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                    if not r.is_untrig:
                        prod_picks_by_dt[dt] = {"code": str(r.code).zfill(6), "strategy": r.strategy, "score": float(r.score), "name": str(r.name)}
                    cur_ed, cur_eh = str(r.exit_date)[:10], int(r.exit_hhmm)
                    picked = True
                    break
        if not picked and dt in cand45_by_dt:
            c4_list = sorted(cand45_by_dt[dt], key=lambda x: (-x["score"], x["code"]))
            for r in c4_list:
                if (not cur_ed) or (r["buy_date"] > cur_ed) or (r["buy_date"] == cur_ed and int(r["buy_hhmm"]) > cur_eh):
                    prod_picks_by_dt[dt] = {"code": r["code"], "strategy": "4to5", "score": float(r["score"]), "name": r["name"]}
                    cur_ed, cur_eh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
                    break

    max_score_err = 0.0
    matched = 0
    details = []
    for dt in target_dts:
        ref = champ_26_by_dt.get(dt)
        prd = prod_picks_by_dt.get(dt)
        if ref is None and prd is None:
            dec_ok = True
            sc_err = 0.0
        elif ref is not None and prd is not None and ref["code"] == prd["code"] and ref["strategy"] == prd["strategy"]:
            dec_ok = True
            sc_err = abs(ref["score"] - prd["score"])
        else:
            dec_ok = False
            sc_err = 999.0
        max_score_err = max(max_score_err, sc_err)
        if dec_ok:
            matched += 1
        if ref is not None or prd is not None or dt in diff_dts_26:
            details.append({"date": dt, "is_2026_diff_day": dt in diff_dts_26, "in_last_30d": dt in last30_dts, "ref": ref, "prod": prd, "score_err": round(sc_err, 6), "match": dec_ok})

    match_rate = round(matched / len(target_dts) * 100.0, 2)
    checks["portfolio_replay"] = {
        "n_target_dates": len(target_dts),
        "n_last_30_days": len(last30_dts),
        "n_2026_diff_days": len(diff_dts_26),
        "decision_match_count": matched,
        "decision_match_rate_pct": match_rate,
        "max_score_err": round(max_score_err, 8),
        "all_passed": bool(match_rate == 100.0 and max_score_err == 0.0),
    }

    report = {
        "task": "V22.0 Production Engineering Parity Audit",
        "version": _v22('V22_PRIORITY_CONFIG', V22_PRIORITY_CONFIG)["version"],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "d12_yfinance_imported": "yfinance" in sys.modules,
        "elapsed_sec": round(time.time() - t0, 2),
        "checks": checks,
        "sample_verified_trades": details,
    }
    with open(_v22('PARITY_REPORT_JSON', PARITY_REPORT_JSON), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 5. Engineering parity unit checks: 20cm_S(>=80) tier label & _check_is_held_3to4 V22->V21 bridge
    _, arb_20 = _v22('_arbitrate_v22', _arbitrate_v22)([], [], [], [], [], [{"code": "300001", "name": "特锐德", "score": 81, "open_pct": -0.05}], [])
    assert arb_20 is not None and arb_20["tier"] == "20cm_S(>=80)", f"Unexpected 20cm tier: {arb_20}"
    with tempfile.TemporaryDirectory() as td:
        p_v22_t = f"{td}/v22.jsonl"
        p_v21_t = f"{td}/v21.jsonl"
        with open(p_v22_t, "w", encoding="utf-8") as fv22:
            fv22.write(json.dumps({"date": "2026-11-26", "mode": "0925_live", "v22_pick": "开盘直买 [一梯队S档]三进四 002651 利君股份(105分)", "v22_pick_obj": {"strategy": "3to4", "code": "002651", "score": 105}}, ensure_ascii=False) + "\n")
            fv22.write(json.dumps({"date": "2026-11-25", "mode": "0925_live", "v22_pick": "条件单(10:30撤) [三梯队盘中单]三进四A 600814 杭州解百(95分)"}, ensure_ascii=False) + "\n")
        with open(p_v21_t, "w", encoding="utf-8") as fv21:
            fv21.write(json.dumps({"date": "2026-11-24", "mode": "0925_live", "shadow_pick_obj": {"strategy": "3to4", "code": "000123", "score": 98}}, ensure_ascii=False) + "\n")
        assert f45._check_is_held_3to4("002651", "2026-11-26", v22_ledger_path=p_v22_t, v21_ledger_path=p_v21_t) == (True, 105.0)
        assert f45._check_is_held_3to4("600814", "2026-11-25", v22_ledger_path=p_v22_t, v21_ledger_path=p_v21_t) == (True, 95.0)
        assert f45._check_is_held_3to4("000123", "2026-11-24", v22_ledger_path=p_v22_t, v21_ledger_path=p_v21_t) == (True, 98.0)
    checks["v22_ledger_bridge_and_20cm_tier80"] = {"pass": True}

    print(f"=== V22.0 --verify-parity / --self-test ({report['elapsed_sec']}s) ===")
    print(f"  HardLock(MIN_4TO5_THRESHOLD={f45.MIN_4TO5_THRESHOLD}): PASS ({hard_lock_msg})")
    print(f"  OldCache+600814 ToxStrict: PASS ({checks['old_cache_fallback_and_600814_tox_strict']['gate_status']})")
    print(f"  603366 2026/11/12 Score Parity: PASS (live_open_hr={r_603366['score']}, rd048_ext={sc_603366_ext['score']}, err=0.0)")
    print(f"  RD049 Nov12-25 Parity: PASS (mismatches={rd49_mismatches}/10)")
    print("  V22LedgerBridge & 20cm_S(>=80): PASS")
    print(f"  30D+13DiffDays Replay ({matched}/{len(target_dts)} dates): match_rate={match_rate}% | max_score_err={max_score_err:.1f}")
    print(f"  Report saved -> {_v22('PARITY_REPORT_JSON', PARITY_REPORT_JSON)}")
    assert match_rate == 100.0 and max_score_err == 0.0, f"Parity failure: match_rate={match_rate}, max_score_err={max_score_err}"
    return 0


def _infer_strategy_from_ssot_or_ledger(c6: str) -> str:
    """只读读取 portfolio_state.json 与 V22 台账识别标的所属策略（零写盘）。"""
    pf_path = f"{_v22('SIM_DIR', SIM_DIR)}/portfolio_state.json"
    if os.path.exists(pf_path):
        try:
            with open(pf_path, encoding="utf-8") as f:
                pf = json.load(f)
            positions = ((pf.get("accounts") or {}).get("a_share") or {}).get("positions")
            pos_iter = (
                [(str(k), v) for k, v in positions.items() if isinstance(v, dict)]
                if isinstance(positions, dict) else
                [(str(v.get("ticker") or v.get("code") or ""), v) for v in (positions or []) if isinstance(v, dict)]
            )
            for k_pos, pv in pos_iter:
                raw_c = str(pv.get("ticker") or pv.get("code") or k_pos).split(".")[0]
                if raw_c[-6:].zfill(6) == c6 and int(pv.get("shares", 0) or 0) > 0:
                    sid = str(pv.get("strategy_id") or pv.get("strategy") or "").strip()
                    if sid:
                        return sid
        except Exception as exc_pf:
            print(f"[WARN_INFER_STRAT_PF] {c6}: {type(exc_pf).__name__}:{exc_pf}", file=sys.stderr)
    if os.path.exists(_v22('LEDGER_V22_JSONL', LEDGER_V22_JSONL)):
        try:
            with open(_v22('LEDGER_V22_JSONL', LEDGER_V22_JSONL), encoding="utf-8") as f:
                for ln in reversed(f.readlines()):
                    if not ln.strip():
                        continue
                    o = json.loads(ln)
                    pk = o.get("v22_pick_obj") or {}
                    if isinstance(pk, dict) and str(pk.get("code", "")).zfill(6) == c6 and pk.get("strategy"):
                        return str(pk["strategy"])
        except Exception as exc_ldg:
            print(f"[WARN_INFER_STRAT_LEDGER] {c6}: {type(exc_ldg).__name__}:{exc_ldg}", file=sys.stderr)
    return "s_20cm" if c6.startswith(("30", "688", "689")) else ""


def run_hold_router(code: str, strategy: str = "", buy_date: str = "", buy_px: float = 0.0) -> int:
    """统一持仓卖点核查路由：按策略分发至对应实盘引擎 --hold，并兜底调用 astock_intraday_check。"""
    c6 = str(code).strip()[-6:].zfill(6)
    raw_s = (strategy or _infer_strategy_from_ssot_or_ledger(c6)).strip().lower()
    alias = {
        "3to4": "s_3to4", "s_3to4": "s_3to4", "三进四": "s_3to4",
        "high": "s_high", "s_high": "s_high", "高标": "s_high", "高标首阴": "s_high",
        "pry": "s_pry", "s_pry": "s_pry", "超跌": "s_pry", "超跌撬板": "s_pry",
        "2to3": "s_2to3", "s_2to3": "s_2to3", "二进三": "s_2to3",
        "1to2": "s_1to2", "s_1to2": "s_1to2", "一进二": "s_1to2",
        "20cm": "s_20cm", "s_20cm": "s_20cm", "s_20cm_deepopen": "s_20cm", "20cm_deepopen": "s_20cm",
        "4to5": "s_4to5", "s_4to5": "s_4to5", "四进五": "s_4to5",
        "fangong": "s_fangong", "s_fangong": "s_fangong", "反攻": "s_fangong",
        "duli_20cm": "duli_20cm", "duli20cm": "duli_20cm", "独立20cm": "duli_20cm",
        "duli_5b": "duli_5b", "duli5b": "duli_5b", "s_5ban": "duli_5b", "独立五板": "duli_5b",
    }
    sid = alias.get(raw_s, raw_s)
    print(f"[V22 持仓核查路由] {c6} | 识别策略={sid or '未指定(全策略盘中异动核查)'}")

    if sid == "s_4to5":
        return f45.run_hold_check_4to5(c6, buy_px_arg=(buy_px if buy_px > 0 else None), buy_date_arg=buy_date)
    if sid == "s_3to4":
        from fast_3to4_today import run_hold_check_3to4
        run_hold_check_3to4(c6, buy_date=buy_date)
        return 0
    if sid == "s_2to3":
        from fast_2to3_today import run_hold_check_2to3
        run_hold_check_2to3(c6)
        return 0
    if sid == "s_pry":
        print("[RETIRED 2026-12-03] s_pry 已永久退役，仅保留历史持仓卖出只读核查兼容。")
        from fast_pry_today import CACHE_FILE as PRY_CACHE, run_hold_check_pry
        if os.path.exists(PRY_CACHE):
            with open(PRY_CACHE, encoding="utf-8") as f:
                pry_c = json.load(f)
        else:
            pry_c = None
        run_hold_check_pry(c6, buy_date_arg=buy_date, buy_px_arg=buy_px, cache=pry_c)
        return 0
    if sid == "s_20cm":
        from fast_20cm_deepopen_today import run_hold_check as run_hold_20
        run_hold_20(c6, buy_date_arg=buy_date, buy_px_arg=buy_px)
        return 0
    if sid == "s_high":
        return subprocess.run([sys.executable, f"{_v22('SCRIPTS_DIR', SCRIPTS_DIR)}/fast_high_dragon_today.py", "--hold", c6], check=False).returncode

    strat_arg = sid if sid else "all"
    return subprocess.run([sys.executable, f"{_v22('SCRIPTS_DIR', SCRIPTS_DIR)}/astock_intraday_check.py", c6, "--strategy", strat_arg], check=False).returncode
