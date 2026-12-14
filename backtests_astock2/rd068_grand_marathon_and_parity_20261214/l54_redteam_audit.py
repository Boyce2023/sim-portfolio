#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD068 Independent Adversarial Red-Team Audit for L5.4 (L54_POL_HYB_POLPURE_15D) Production Code.

Strictly READ-ONLY on all production files. Uses tempfile.TemporaryDirectory() for all EOD/09:25 simulations.
"""
from __future__ import annotations

import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

import datetime
import difflib
import json
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
V3_DIR = SIM / "backtests_astock/v3_long_term_strategy"
ARC_DIR = V3_DIR / "_archive/20261215_before_l54_upgrade"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))

import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402
import l48_attention_rules as l48  # noqa: E402
import l53_track_guard as l53  # noqa: E402
import l54_polpure_filler as l54  # noqa: E402
import live_auction_scan as las  # noqa: E402
import v3_daily_pipeline as v3p  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported transitively"

RESULTS: list[dict[str, Any]] = []


def rec(check_id: str, av: str, severity: str, passed: bool, detail: str) -> None:
    RESULTS.append({"id": check_id, "av": av, "severity": severity, "passed": bool(passed), "detail": detail})
    tag = "PASS" if passed else f"FAIL[{severity}]"
    print(f"  [{tag:10s}] {check_id}: {detail}", flush=True)


def audit_av1_filler_math_and_pit(env_live: dict[str, Any]) -> None:
    print("\n=== AV1: l54_polpure_filler.py Math, PIT, Live L2 R1 & Edge Faults ===", flush=True)
    # 1.1 Verify all 17 constants against 04_l60_synthesizer.py
    exp_spec = {
        "strategy_id": "L6_POL_PURE", "hold_days": 15, "exit_mode": "l52_trail", "min_n": 2,
        "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5, "listed_days_min": 120, "lasa_max": 16.0,
        "abps_min": 2.5, "real_turn_max": 18.0, "ew_dd20_max": -0.08, "mkt_up_min": 0.60,
        "pos60_max": 0.55, "ret20_max": -0.10, "ret1_min": 0.035, "clv_min": 0.50,
        "excluded_tiers": ("T4_边缘观察", "NONE"),
    }
    diff_k = {k: (l54.L54_FILLER_SPEC.get(k), v) for k, v in exp_spec.items() if l54.L54_FILLER_SPEC.get(k) != v}
    rec("AV1_SPEC_17GATES", "AV1", "P0", not diff_k, f"17 filler spec constants match={not diff_k}, diffs={diff_k}")

    # 1.2 Verify daily_l2_r1 exact parity on 2026-12-11 using prior PIT snapshot (2026-11-30)
    pit = pd.read_parquet(l54.ML_PIT_PQ, columns=["as_of_date", "code6", "l2_id", "stock_ml_rank", "stock_ml_weight"])
    pit["d"] = pit["as_of_date"].astype(str).str[:10]
    snaps = sorted(pit["d"].unique())
    prev_snap = [s for s in snaps if s < "2026-12-11"][-1]
    pit_prev = pit[(pit["d"] == prev_snap) & (pit["stock_ml_rank"] <= 2)]
    pit_l2 = {}
    for r in pit_prev.itertuples(index=False):
        pit_l2.setdefault(str(r.l2_id), []).append((str(r.code6).zfill(6), float(r.stock_ml_weight)))
    t11 = int(env_live["d2i"]["2026-12-11"])
    ctx54 = l54.build_l54_filler_ctx("2026-12-14", use_live_master_from="2026-12-14")
    calc11 = l54._compute_live_l2_r1_day(env_live, t11, pit_l2)
    ign11 = ctx54["ign_by_date"]["2026-12-11"]
    max_d = max(abs(calc11[k] - ign11[k]) for k in set(calc11) & set(ign11))
    rec("AV1_LIVE_L2_R1_PARITY", "AV1", "P1", max_d < 1e-6 and len(calc11) == 82, f"82 tracks max_diff={max_d:.10f} (snap={prev_snap})")

    # 1.3 Check _parse_live_l2_weights dead JSON loop (missing stock_ml_rank key)
    lm = pd.read_parquet(l54.ML_LIVE_PQ, columns=["code6", "primary_l2_id", "primary_weight", "secondary_l2_id", "secondary_weight", "mainlines_json"])
    json_hits, mismatches = 0, 0
    for r in lm.itertuples(index=False):
        items = json.loads(str(r.mainlines_json)) if r.mainlines_json else []
        if any(int(it.get("stock_ml_rank") or 99) <= 2 for it in items):
            json_hits += 1
        got = [(l2, round(w, 6)) for l2, w, _ in l54._parse_live_l2_weights(r.mainlines_json, str(r.primary_l2_id or ""), float(r.primary_weight or 0.0), str(r.secondary_l2_id or ""), float(r.secondary_weight or 0.0))]
        exp = [(str(it["l2_id"]), round(float(it["weight"]), 6)) for it in items[:2] if it.get("l2_id") and float(it.get("weight") or 0) > 0]
        if got != exp:
            mismatches += 1
    rec("AV1_PARSE_LIVE_WEIGHTS_JSON_DEADCODE", "AV1", "P2", json_hits > 0, f"json_loop_hits={json_hits}/{len(lm)} (dead code: ML_LIVE mainlines_json has no stock_ml_rank key; fallback matches items[:2] with {mismatches} mismatches)")

    # 1.4 Repro _compute_px_mkt_context_t KeyError if target_date missing in a_daily.parquet
    env_fake = dict(env_live)
    env_fake["cal"] = np.append(env_live["cal"], "2026-12-15")
    crashed_keyerr = False
    err_txt = ""
    try:
        l54._compute_px_mkt_context_t(env_fake, len(env_fake["cal"]) - 1, "2026-12-15")
    except KeyError as exc:
        crashed_keyerr = True
        err_txt = f"KeyError({exc})"
    rec("AV1_MKT_CTX_MISSING_DATE_CRASH", "AV1", "P1", not crashed_keyerr, f"target_date absent in a_daily.parquet -> uncaught {err_txt} (l54_polpure_filler.py:308 lacks d not in d2i_m guard)")

    # 1.5 Repro hardcoded null_pct=0.0 on empty fin_codes / empty t12_map / NaN ew_dd20 & mkt_up
    l53_ctx = l53.build_l53_ctx("2026-12-14", use_live_master_from="2026-12-14")
    f_empty_fin = l54.score_l54_filler_date(env_live, "2026-12-14", l53_ctx=l53_ctx, l54_ctx={**ctx54, "fin_codes": set()}, is_live=True)
    rec("AV1_EMPTY_FIN_CODES_FAILCLOSED", "AV1", "P1", f_empty_fin["critical"] is True or f_empty_fin["factor_stats"]["is_financial"]["null_pct"] > 0.01, f"fin_codes=set() -> critical={f_empty_fin['critical']}, fstats[is_financial]={f_empty_fin['factor_stats'].get('is_financial')}")
    f_empty_t12 = l54.score_l54_filler_date(env_live, "2026-12-14", l53_ctx=l53_ctx, l54_ctx={**ctx54, "t12_map": {}, "live_t12": {}}, is_live=True)
    rec("AV1_EMPTY_ML_T12_FAILCLOSED", "AV1", "P1", f_empty_t12["critical"] is True or f_empty_t12["factor_stats"]["ml_any_t12"]["null_pct"] > 0.02, f"t12_map={{}} & live_t12={{}} -> critical={f_empty_t12['critical']}, fstats[ml_any_t12]={f_empty_t12['factor_stats'].get('ml_any_t12')}")

    orig_ctx_fn = l54._compute_px_mkt_context_t
    try:
        l54._compute_px_mkt_context_t = lambda e, ti, td: (float("nan"), float("nan"))
        f_nan_mkt = l54.score_l54_filler_date(env_live, "2026-12-14", l53_ctx=l53_ctx, l54_ctx=ctx54, is_live=True)
    finally:
        l54._compute_px_mkt_context_t = orig_ctx_fn
    rec("AV1_NAN_EWDD20_MKTUP_FAILCLOSED", "AV1", "P1", f_nan_mkt["critical"] is True, f"ew_dd20=NaN, mkt_up=NaN -> critical={f_nan_mkt['critical']}, fstats[mkt_up]={f_nan_mkt['factor_stats'].get('mkt_up')}")


def audit_av2_causal_yield_and_filler_exits(env_live: dict[str, Any]) -> None:
    print("\n=== AV2: CAUSAL_YIELD_NEXT_OPEN, 15D l52_trail Filler Exits & 09:25 Edge Cases ===", flush=True)
    # 2.1 Verify exact 15D l52_trail exit parity on all 3 historical non-yield filler trades
    env24 = l41.build_l41_env(as_of_date="2024-07-05", warmup_cal_days=220, allow_live_fetch=False)
    cal24 = list(env24["cal"])
    hist_cases = [
        ("300429.SZ", "300429", "2024-02-23", "2024-03-15"),
        ("300624.SZ", "300624", "2024-04-24", "2024-05-20"),
        ("600711.SH", "600711", "2024-06-11", "2024-07-02"),
    ]
    exit_matches = 0
    for tk, c6, ent_d, exp_ex_d in hist_cases:
        j = env24["t2j"][tk]
        ti_e = env24["d2i"][ent_d]
        px_raw = round(float(env24["ao"][ti_e, j]) * (float(env24["cl_raw"][ti_e, j]) / float(env24["ac_ff"][ti_e, j])), 4)
        pos = {"strat": "L6_POL_PURE", "ticker": tk, "code": c6, "entry_date": ent_d, "entry_px": px_raw, "is_filler": True}
        nxt_d = ""
        for ti in range(ti_e, env24["d2i"][exp_ex_d] + 1):
            ev = l41.evaluate_held_position_l41(env24, str(cal24[ti]), pos)
            if ev.get("exit_signal_reason"):
                nxt_d = str(cal24[ti + 1])
                break
        if nxt_d == exp_ex_d:
            exit_matches += 1
    rec("AV2_FILLER_15D_HIST_EXITS", "AV2", "P0", exit_matches == 3, f"3 historical non-yield filler trades matched exact 15D exit date: {exit_matches}/3")

    # 2.2 Synthetic ThickTrail + ZT-Ride 15D/18D test on L6_POL_PURE in evaluate_held_position_l41
    env_syn = {
        "cal": np.array([f"2026-01-{i+1:02d}" for i in range(20)], dtype="<U10"),
        "d2i": {f"2026-01-{i+1:02d}": i for i in range(20)},
        "t2j": {"600711.SH": 0},
        "cl_raw": np.full((20, 1), 10.0, dtype=np.float32),
        "ac_ff": np.full((20, 1), 10.0, dtype=np.float32),
        "ah": np.full((20, 1), 10.0, dtype=np.float32),
        "al": np.full((20, 1), 10.0, dtype=np.float32),
        "ht": np.ones((20, 1), dtype=bool),
        "is_zt": np.zeros((20, 1), dtype=bool),
    }
    # Peak +26% on day 3 (12.6), pullback on day 4 to 11.3 (+13%, dd=13%>=9%, MA4=11.475, 11.3<11.475*0.998)
    px_seq = [10.0, 12.0, 12.6, 11.3] + [11.3] * 16
    for i, pv in enumerate(px_seq):
        env_syn["cl_raw"][i, 0] = env_syn["ac_ff"][i, 0] = env_syn["ah"][i, 0] = env_syn["al"][i, 0] = pv
    pos_fl = {"strat": "L6_POL_PURE", "ticker": "600711.SH", "code": "600711", "entry_date": "2026-01-01", "entry_px": 10.0, "is_filler": True}
    ev_tt = l41.evaluate_held_position_l41(env_syn, "2026-01-04", pos_fl)
    rec("AV2_FILLER_THICK_TRAIL", "AV2", "P0", ev_tt["thick_trail_triggered"] and "MA5_HARVEST" in str(ev_tt["exit_signal_reason"]), f"D4 ThickTrail on L6_POL_PURE: trig={ev_tt['thick_trail_triggered']}, reason={ev_tt['exit_signal_reason']}")

    # ZT-Ride on D15 (hold -> no exit) and D18 (cap 15+3 reached -> TIME_EXIT_15D)
    env_syn["cl_raw"][:, 0] = env_syn["ac_ff"][:, 0] = env_syn["ah"][:, 0] = env_syn["al"][:, 0] = 10.5
    env_syn["is_zt"][14, 0] = True  # day 15
    env_syn["is_zt"][17, 0] = True  # day 18
    ev_d15_zt = l41.evaluate_held_position_l41(env_syn, "2026-01-15", pos_fl)
    ev_d18_zt = l41.evaluate_held_position_l41(env_syn, "2026-01-18", pos_fl)
    rec("AV2_FILLER_ZT_RIDE_15D_18D", "AV2", "P0", ev_d15_zt["zt_ride_active"] and (ev_d15_zt["exit_signal_reason"] is None) and (not ev_d18_zt["zt_ride_active"]) and ev_d18_zt["exit_signal_reason"] == "TIME_EXIT_15D", f"D15 ZT-ride active={ev_d15_zt['zt_ride_active']} exit={ev_d15_zt['exit_signal_reason']} | D18 cap exit={ev_d18_zt['exit_signal_reason']}")

    # 2.3 End-to-end v3_daily_pipeline.run_eod with slot1_is_filler=True (Causal Yield vs TimeExit priority vs RED_SCAN_FAULT)
    rep_live = json.loads((V3_DIR / "latest_eod_report.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        st_p = Path(td) / "state_filler_hold.json"
        st_filler = v3p._default_state()
        st_filler["slot1_is_filler"] = True
        st_filler["slot1"]["position"] = {
            "strat": "L6_POL_PURE", "strategy_cn": v3p.STRAT_CN["L6_POL_PURE"],
            "code": "600711", "ticker": "600711.SH", "name": "盛屯矿业",
            "entry_px": 10.0, "entry_date": "2026-12-10", "signal_date": "2026-12-09",
            "entry_score": 3.5, "switch_count": 0, "actual_position_pct": 100,
            "peak_c": 10.0, "peak_h_pct": 0.0, "max_loss_pct": 0.0,
            "hold_days": 3, "recl": False, "last_eval_date": "2026-12-11", "cur_ret_pct": 0.0, "is_filler": True,
        }
        st_p.write_text(json.dumps(st_filler, ensure_ascii=False), encoding="utf-8")
        args_eod = SimpleNamespace(
            eod=True, as_of="2026-12-14", dry_run=True, no_push=True, no_notify=True,
            morning_refresh=False, check_zsxq_shadow=False, notify=False, force=False,
            out_json=str(Path(td) / "out_yield.json"), state=str(st_p),
        )
        rep_y = v3p.run_eod(args_eod)
        ok_y_eod = (
            rep_y["slot1_action"] == "CAUSAL_YIELD_NEXT_OPEN"
            and len(rep_y["pending_yields"]) == 1
            and rep_y["pending_yields"][0]["trigger"] == "STRICT_PURE_EOD_TG"
            and rep_y["pending_yields"][0]["old_code"] == "600711"
            and len(rep_y["pending_yields"][0]["candidates"]) > 0
            and rep_y["status"] == "GREEN"
        )
        rec("AV2_EOD_CAUSAL_YIELD_E2E", "AV2", "P0", ok_y_eod, f"run_eod(slot1_is_filler=True, 2026-12-14): act={rep_y['slot1_action']}, n_yields={len(rep_y['pending_yields'])}, top1_new={rep_y['pending_yields'][0]['candidates'][0]['code'] if rep_y['pending_yields'] else None}")

        # Check handoff_for_0925 consistency on CAUSAL_YIELD_NEXT_OPEN
        ho = rep_y.get("handoff_for_0925") or {}
        ho_ok = ("让路" in str(ho.get("one_line_summary")) or "YIELD" in str(ho.get("one_line_summary"))) and bool(ho.get("must_sell_today"))
        rec("AV2_HANDOFF_CAUSAL_YIELD_CONTRACT", "AV2", "P2", ho_ok, f"handoff must_sell_today={ho.get('must_sell_today')}, one_line='{str(ho.get('one_line_summary'))[:65]}'")

        # TimeExit 15D takes precedence over CAUSAL_YIELD_NEXT_OPEN on same EOD
        st_p15 = Path(td) / "state_filler_d15.json"
        st_f15 = json.loads(json.dumps(st_filler))
        st_f15["slot1"]["position"]["entry_date"] = "2026-11-24"  # >= 15 trading days by 2026-12-14
        st_p15.write_text(json.dumps(st_f15, ensure_ascii=False), encoding="utf-8")
        args_d15 = SimpleNamespace(**{**args_eod.__dict__, "state": str(st_p15), "out_json": str(Path(td) / "out_d15.json")})
        rep_d15 = v3p.run_eod(args_d15)
        ok_d15 = rep_d15["slot1_action"].startswith("SELL_") and len(rep_d15["pending_sells"]) == 1 and len(rep_d15["pending_yields"]) == 0
        rec("AV2_EOD_FILLER_TIME_EXIT_OVER_YIELD", "AV2", "P0", ok_d15, f"D>=15 filler on L5.3 signal day: act={rep_d15['slot1_action']}, sells={len(rep_d15['pending_sells'])}, yields={len(rep_d15['pending_yields'])}")

    # 2.4 09:25 live_auction_scan.py edge cases (all-new > +4.5%, check_0925_nonpol_miss2_veto, same-code swap, BUY_L54_FILLER RED_SCAN_FAULT, missing l45_a1c_ctx)
    orig_qt, orig_a1c, orig_mnh = las._fetch_qt_rich_quotes, las.load_full_market_0925_for_a1c, las.mnh.load_news_catalyst_raw
    try:
        n_a1c = len((rep_live.get("l45_a1c_ctx") or {}).get("codes") or [1])
        las.load_full_market_0925_for_a1c = lambda ctx, ymd, allow_tencent_fallback=True: (np.full(n_a1c, 10.0), np.full(n_a1c, 10.0), np.ones(n_a1c, dtype=bool), {}, {"source": "mock_qmt", "valid_open": 4200, "failed_chunks": []})
        las.mnh.load_news_catalyst_raw = lambda *a, **kw: (None, "MOCK")
        args_dry = SimpleNamespace(dry_run=True, force=True, notify=False, no_push=True, no_notify=True, wait_sec=0)

        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "rep.json"
            c_sg = {
                "slot": "slot1", "rank": 1, "code": "300394", "ticker": "300394.SZ", "name": "天孚通信",
                "strat": "SG", "branch": "SG", "strategy_cn": "主升突破龙头 (SG)", "score": 115.0,
                "close_raw": 100.0, "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5, "ban_cap_pct": 4.5, "ban_px": 104.5,
                "amt_yi": 50.0, "non_dead": 1, "wave_elo_miss_streak": 0, "mainline_core_tier": "T1_双硬核核心",
            }
            base_y = {
                **rep_live, "status": "GREEN", "pending_buys": [], "pending_sells": [], "pending_upgrades": [],
                "l53_summary": {**(rep_live.get("l53_summary") or {}), "mkt_amt_yi": 15000.0},
                "pending_yields": [{"slot": "slot1", "capital_pct": 100, "old_code": "600711", "old_ticker": "600711.SH", "old_name": "盛屯矿业", "old_strat": "L6_POL_PURE", "old_close_raw": 10.0, "candidates": [c_sg]}],
            }
            # Case A: All new L5.3 candidates open > +4.5% -> HOLD_KEEP, zero sell instruction
            las._fetch_qt_rich_quotes = lambda codes, amt20_map=None: {
                "600711": {"code": "600711", "name": "盛屯矿业", "open": 10.1, "prev_close": 10.0, "price": 10.1, "source": "mock"},
                "300394": {"code": "300394", "name": "天孚通信", "open": 106.0, "prev_close": 100.0, "price": 106.0, "source": "mock"},
            }
            rp.write_text(json.dumps(base_y, ensure_ascii=False), encoding="utf-8")
            msg_hi, det_hi = las.scan_daily(str(rp), args_dry)
            ok_hi = det_hi["slots"]["slot1"]["action"] == "HOLD_KEEP" and det_hi["slots"]["slot1"]["picked"] is None and "继续持有旧补位" in msg_hi and "换买新" not in msg_hi
            rec("AV2_0925_YIELD_NEW_GAP_GT45", "AV2", "P0", ok_hi, f"new open +6.0% -> act={det_hi['slots']['slot1']['action']}, clean_msg={ok_hi}")

            # Case B: New L5.3 Top1 triggers check_0925_nonpol_miss2_veto -> HOLD_KEEP, zero sell instruction
            c_veto = {**c_sg, "wave_elo_miss_streak": 2}
            rep_v = {**base_y, "pending_yields": [{**base_y["pending_yields"][0], "candidates": [c_veto]}]}
            las._fetch_qt_rich_quotes = lambda codes, amt20_map=None: {
                "600711": {"code": "600711", "name": "盛屯矿业", "open": 10.1, "prev_close": 10.0, "price": 10.1, "source": "mock"},
                "300394": {"code": "300394", "name": "天孚通信", "open": 101.0, "prev_close": 100.0, "price": 101.0, "source": "mock"},
            }
            rp.write_text(json.dumps(rep_v, ensure_ascii=False), encoding="utf-8")
            msg_v, det_v = las.scan_daily(str(rp), args_dry)
            ok_v = det_v["slots"]["slot1"]["action"] == "HOLD_KEEP" and det_v["slots"]["slot1"]["picked"] is None and "继续持有旧补位" in msg_v and "换买新" not in msg_v
            rec("AV2_0925_YIELD_MISS2_VETO", "AV2", "P0", ok_v, f"new miss=2 veto -> act={det_v['slots']['slot1']['action']}, clean_msg={ok_v}")

            # Case C: BUY_L54_FILLER + RED_SCAN_FAULT (fetch error) clears buy banner 100%
            c_fl = {
                "slot": "slot1", "rank": 1, "code": "600711", "ticker": "600711.SH", "name": "盛屯矿业",
                "strat": "L6_POL_PURE", "branch": "L6_POL_PURE", "strategy_cn": "L5.4 补位纯净政策底 (L6_POL_PURE 15D)",
                "is_filler": True, "score": 3.8, "close_raw": 10.0, "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5,
                "ban_cap_pct": 4.5, "ban_px": 10.45, "amt_yi": 12.0, "non_dead": 1,
            }
            rep_fl = {**rep_live, "status": "GREEN", "pending_buys": [c_fl], "pending_sells": [], "pending_upgrades": [], "pending_yields": []}
            las._fetch_qt_rich_quotes = lambda codes, amt20_map=None: {
                "600711": {"code": "600711", "name": "盛屯矿业", "open": 10.1, "prev_close": 10.0, "price": 10.1, "source": "mock"},
                "__fetch_errors__": {"errors": ["chunk_0:Timeout"]},
            }
            rp.write_text(json.dumps(rep_fl, ensure_ascii=False), encoding="utf-8")
            msg_ff, det_ff = las.scan_daily(str(rp), args_dry)
            ok_ff = det_ff["slots"]["slot1"]["action"] == "RED_SCAN_FAULT" and det_ff["slots"]["slot1"]["picked"] is None and "空仓补位买入" not in msg_ff
            rec("AV2_0925_FILLER_BUY_RED_FAULT", "AV2", "P0", ok_ff, f"BUY_L54_FILLER + fetch_err -> act={det_ff['slots']['slot1']['action']}, picked={det_ff['slots']['slot1']['picked']}, zero_buy_leak={ok_ff}")

            # Case D: Missing l45_a1c_ctx at 09:25 on CAUSAL_YIELD_NEXT_OPEN -> does it silently bypass A1c & print GREEN?
            rep_no_a1c = {**base_y, "l45_a1c_ctx": None}
            las._fetch_qt_rich_quotes = lambda codes, amt20_map=None: {
                "600711": {"code": "600711", "name": "盛屯矿业", "open": 10.1, "prev_close": 10.0, "price": 10.1, "source": "mock"},
                "300394": {"code": "300394", "name": "天孚通信", "open": 101.0, "prev_close": 100.0, "price": 101.0, "source": "mock"},
            }
            rp.write_text(json.dumps(rep_no_a1c, ensure_ascii=False), encoding="utf-8")
            _, det_na = las.scan_daily(str(rp), args_dry)
            ok_na = det_na["slots"]["slot1"]["action"] == "RED_SCAN_FAULT" and not det_na["factor_coverage_0925"]["ok"]
            rec("AV2_0925_MISSING_A1C_CTX_FAILCLOSED", "AV2", "P1", ok_na, f"l45_a1c_ctx=None on CAUSAL_YIELD -> act={det_na['slots']['slot1']['action']}, fc_0925={det_na['factor_coverage_0925']['status']} (bypassed A1c & reported GREEN!)")

            # Case E: Same-code yield swap (old_code == new_code)
            c_same = {**c_sg, "code": "600711", "ticker": "600711.SH", "name": "盛屯矿业", "close_raw": 10.0}
            rep_same = {**base_y, "pending_yields": [{**base_y["pending_yields"][0], "candidates": [c_same]}]}
            las._fetch_qt_rich_quotes = lambda codes, amt20_map=None: {
                "600711": {"code": "600711", "name": "盛屯矿业", "open": 10.1, "prev_close": 10.0, "price": 10.1, "source": "mock"},
            }
            rp.write_text(json.dumps(rep_same, ensure_ascii=False), encoding="utf-8")
            msg_sm, det_sm = las.scan_daily(str(rp), args_dry)
            self_swap_bad = ("卖旧补位 600711" in msg_sm) and ("600711" in msg_sm.split("换买新")[-1]) if "换买新" in msg_sm else False
            rec("AV2_0925_SAME_CODE_SELF_SWAP_GUARD", "AV2", "P2", not self_swap_bad, f"old=600711 & new=600711 -> act={det_sm['slots']['slot1']['action']}, emits_sell_then_rebuy_same_stock={self_swap_bad}")
    finally:
        las._fetch_qt_rich_quotes, las.load_full_market_0925_for_a1c, las.mnh.load_news_catalyst_raw = orig_qt, orig_a1c, orig_mnh


def audit_av3_av4_av5() -> None:
    print("\n=== AV3: F_DM_LASA5 Deletion, G_PF7B_PM0/F_DM_LASA1 Invariance & L5.1 Cleanup ===", flush=True)
    # 3.1 Verify G_PF7B_PM0, F_DM_LASA1, FROZEN_L53_SPEC untouched vs backup
    old_l46 = (ARC_DIR / "l46_rules.py").read_text(encoding="utf-8")
    new_l46 = (V3_DIR / "l46_rules.py").read_text(encoding="utf-8")
    lasa1_line = "pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])"
    pf7b_line = 'pf7b_blocked = (br == "POL") & (sc >= thr) & (pm1_cnt == 0.0) & (~counter_ok)'
    ok_inv = (
        lasa1_line in old_l46 and lasa1_line in new_l46
        and pf7b_line in old_l46 and pf7b_line in new_l46
        and l46.FROZEN_L53_SPEC.get("enable_dm_lasa5", True) is True
        and l46.FROZEN_L54_SPEC.get("enable_dm_lasa5") is False
    )
    rec("AV3_LASA1_PF7B_L53_INVARIANT", "AV3", "P0", ok_inv, f"F_DM_LASA1 & G_PF7B_PM0 verbatim unchanged; L53 enable_dm_lasa5={l46.FROZEN_L53_SPEC.get('enable_dm_lasa5', True)} vs L54={l46.FROZEN_L54_SPEC.get('enable_dm_lasa5')}")

    # 3.2 Verify catalog has zero lhb_lasa_5d_max in LIVE_PROD
    cat = json.loads((DATA_DIR / "astock2_strategy_catalog.json").read_text(encoding="utf-8"))
    lasa5_live = [s["id"] for s in cat["strategies"] if s.get("stage") == "LIVE_PROD" and any(f["name"] == "lhb_lasa_5d_max" for f in (s.get("required_factors") or []))]
    rec("AV3_CATALOG_NO_LASA5", "AV3", "P0", not lasa5_live, f"LIVE_PROD strategies with lhb_lasa_5d_max={lasa5_live}")

    # 3.3 Verify zero l51_wideband in prod .py & LaunchAgents; check stale .pyc
    rg_prod = subprocess.run(
        ["rg", "-ni", "l51_wideband|wideband|wb_h|wide_cand|wide_0925|wb_line|wb_0925",
         str(V3_DIR), str(Path.home() / "Library/LaunchAgents"),
         "-g", "!*_archive*", "-g", "!latest_eod_report.json", "-g", "!*.log"],
        capture_output=True, text=True,
    )
    rec("AV3_L51_WIDEBAND_SRC_ZERO", "AV3", "P0", rg_prod.returncode == 1 and not rg_prod.stdout.strip(), f"prod/LaunchAgents text residuals={len(rg_prod.stdout.splitlines())}")
    stale_pyc = (V3_DIR / "__pycache__/l51_wideband_helper.cpython-313.pyc").exists()
    rec("AV3_L51_STALE_PYC", "AV3", "P2", not stale_pyc, f"__pycache__/l51_wideband_helper.cpython-313.pyc exists={stale_pyc}")

    print("\n=== AV4: v3_live_state.json Safety & Schema Compatibility ===", flush=True)
    st_raw = json.loads((V3_DIR / "v3_live_state.json").read_text(encoding="utf-8"))
    ok_st = (
        st_raw["slot1"]["position"] is None
        and st_raw["strategy_version"] == "L5.4"
        and st_raw["strategy_spec"] == "L54_POL_HYB_POLPURE_15D"
        and st_raw["architecture"] == "SINGLE_SLOT_100_L54_POL_HYB_POLPURE_15D"
        and st_raw["slot1_is_filler"] is False
        and st_raw["causal_yield_pending"] is None
        and st_raw["slot1"]["capital_pct"] == 100
        and st_raw["slot2"]["enabled"] is False
    )
    rec("AV4_LIVE_STATE_SAFE", "AV4", "P0", ok_st, f"slot1.position={st_raw['slot1']['position']}, ver={st_raw['strategy_version']}, is_filler={st_raw['slot1_is_filler']}, yield_pending={st_raw['causal_yield_pending']}")
    # Old L5.3 state -> _normalize_state backward compat
    old_st = json.loads((ARC_DIR / "v3_live_state.json").read_text(encoding="utf-8"))
    norm_st = v3p._normalize_state(old_st)
    rec("AV4_OLD_STATE_COMPAT", "AV4", "P1", norm_st["strategy_version"] == "L5.4" and "slot1_is_filler" in norm_st and "causal_yield_pending" in norm_st, f"old L5.3 state normalized cleanly -> ver={norm_st['strategy_version']}, spec={norm_st['strategy_spec']}")

    print("\n=== AV5: [FACTOR_COVERAGE] 73/73 & 23/23 Gate Authenticity ===", flush=True)
    rep = json.loads((V3_DIR / "latest_eod_report.json").read_text(encoding="utf-8"))
    l54_req_f = [f["name"] for s in cat["strategies"] if s["id"] == "l54_polpure_filler" for f in s["required_factors"]]
    l54_req_g = [g["gate_id"] for s in cat["strategies"] if s["id"] == "l54_polpure_filler" for g in s["required_gates"]]
    fstats_live = rep.get("factor_stats") or {}

    missing_in_live_fstats = [fn for fn in l54_req_f if fn not in fstats_live and fn not in ("mainline_core_tier", "wave_elo_score")]
    rec("AV5_ALL_L54_FACTORS_IN_FSTATS", "AV5", "P1", not missing_in_live_fstats, f"L5.4 catalog factors absent from live factor_stats: {missing_in_live_fstats}")

    # Test empty factor_stats={} -> MUST fail RED_SCAN_FAULT
    r_emp = {"strategy_version": "L5.4", "factor_stats": {}, "a1c_ctx": rep["l45_a1c_ctx"], "l53_meta": rep["l53_summary"]}
    fc_emp = l46.verify_catalog_factor_coverage(r_emp, rep["feed_status"], as_of="2026-12-14", stage="EOD")
    rec("AV5_EMPTY_FSTATS_REJECTED", "AV5", "P1", not fc_emp["ok"], f"factor_stats={{}} -> status={fc_emp['status']} verified={fc_emp['verified']}/{fc_emp['total']} (l46_rules.py:2380-2395 never fails when fname not in fstats if deps non-empty!)")

    # Test dropping each of the 19 L5.4 factors from factor_stats
    uncaught_drop = []
    for fn in l54_req_f:
        fs_m = {k: v for k, v in fstats_live.items() if k != fn}
        fc_m = l46.verify_catalog_factor_coverage({**r_emp, "factor_stats": fs_m}, rep["feed_status"], as_of="2026-12-14", stage="EOD")
        if fc_m["ok"]:
            uncaught_drop.append(fn)
    rec("AV5_DROP_SINGLE_L54_FACTOR_CAUGHT", "AV5", "P1", not uncaught_drop, f"uncaught when single factor removed from factor_stats: {len(uncaught_drop)}/19 -> {uncaught_drop[:6]}...")

    # Test breaking each of the 3 new gates via feed_status critical=True
    gate_caught = 0
    for gid in l54_req_g:
        deps = l46._GATE_FEED_DEPS.get(gid) or ()
        if not deps:
            continue
        fs_bad = {**rep["feed_status"], deps[0]: {"status": "RED_FAULT", "critical": True}}
        fc_g = l46.verify_catalog_factor_coverage({**r_emp, "factor_stats": fstats_live}, fs_bad, as_of="2026-12-14", stage="EOD")
        if (not fc_g["ok"]) and (gid in fc_g["missing_names"]):
            gate_caught += 1
    rec("AV5_NEW_3_GATES_CAUGHT", "AV5", "P1", gate_caught == 3, f"3 new L5.4 gates triggered RED_SCAN_FAULT on feed fault: {gate_caught}/3 ({l54_req_g})")


def main() -> None:
    env_live = l41.build_l41_env(as_of_date="2026-12-14", warmup_cal_days=120, allow_live_fetch=False)
    audit_av1_filler_math_and_pit(env_live)
    audit_av2_causal_yield_and_filler_exits(env_live)
    audit_av3_av4_av5()

    p0_fails = [r for r in RESULTS if (not r["passed"]) and r["severity"] == "P0"]
    p1_fails = [r for r in RESULTS if (not r["passed"]) and r["severity"] == "P1"]
    p2_fails = [r for r in RESULTS if (not r["passed"]) and r["severity"] == "P2"]
    verdict = "BLOCK_FIX_FIRST" if (p0_fails or p1_fails) else "PASS_ZERO_P0_P1"

    summary = {
        "verdict": verdict,
        "total_checks": len(RESULTS),
        "passed": sum(1 for r in RESULTS if r["passed"]),
        "p0_fails": p0_fails,
        "p1_fails": p1_fails,
        "p2_fails": p2_fails,
        "results": RESULTS,
    }
    print(f"\n=== RED-TEAM SUMMARY: {verdict} | PASS={summary['passed']}/{summary['total_checks']} | P0={len(p0_fails)} P1={len(p1_fails)} P2={len(p2_fails)} ===", flush=True)
    out_json = RD068_DIR / "l54_redteam_audit_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
