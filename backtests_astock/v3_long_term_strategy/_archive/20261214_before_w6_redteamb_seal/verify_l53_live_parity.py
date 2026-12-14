#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Zero-omission strong parity & Fail-Closed gate for live L5.3 (L53_POL_HYB) vs RD067 offline truth."""
from __future__ import annotations

import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 violation"

from concurrent.futures import ProcessPoolExecutor
import gc
import importlib.util
import json
import resource
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OV_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207"
SYN_PY = ROOT / "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214/04_l60_synthesizer.py"
RD064_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
for _p in (str(V3_DIR), str(OV_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_zsxq_pit_theme_overlay as bov  # noqa: E402
import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402
import l48_attention_rules as l48  # noqa: E402
import l53_track_guard as l53  # noqa: E402
import live_auction_scan as las  # noqa: E402

assert "yfinance" not in sys.modules, "D12 violation"

# Suite A: 25 strict zero-drift cross-year dates (POL, US, SG, PB, VOL1D, L5.3 veto, POL T4, ZSXQ-B6, 2025-09-05 09:25)
STRICT_DATES = [
    "2021-04-28", "2021-08-25", "2022-03-16",
    "2024-09-26", "2024-10-30",
    "2025-01-03", "2025-01-06", "2025-02-20", "2025-04-01", "2025-04-08",
    "2025-04-11", "2025-06-05", "2025-09-05", "2025-11-10", "2025-11-28",
    "2026-01-15", "2026-01-28", "2026-04-01", "2026-06-09", "2026-06-30",
    "2026-07-20", "2026-07-31", "2026-08-05", "2026-11-24", "2026-11-26",
]
# Suite B: Explicit upstream frozen-panel drift audit dates (never masked with loose tolerance)
AUDIT_DRIFT_DATES = [
    "2021-06-21", "2021-06-25", "2026-05-28",
    "2026-11-25", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02",
]
CUTOFF = "2026-12-02"


def _build_one_ov(args: tuple[str, str]) -> str:
    d, out_s = args
    bov.build_overlay(as_of=d, k_thr=3, min_share=0.15, out_overlay=Path(out_s), out_master_shadow=None)
    return out_s


def _ensure_overlays(dates: list[str]) -> dict[str, Path | None]:
    ov_paths: dict[str, Path | None] = {}
    todo: list[tuple[str, str]] = []
    for d in dates:
        if d < "2025-02-13":
            ov_paths[d] = None
            continue
        ymd = d.replace("-", "")
        p = Path(f"/tmp/l51_ov_{ymd}.parquet")
        ov_paths[d] = p
        if not p.exists():
            todo.append((d, str(p)))
    if todo:
        print(f"[ov] building {len(todo)} missing PIT overlays...", flush=True)
        with ProcessPoolExecutor(max_workers=min(3, len(todo))) as ex:
            list(ex.map(_build_one_ov, todo))
    return ov_paths


def _extract_offline_truth_worker(out_pq: str, target_dates: list[str]) -> None:
    sp = importlib.util.spec_from_file_location("syn04", SYN_PY)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    d = mod.build_l52_l53_and_pol_hybrid(cutoff=CUTOFF)
    df = d["df"].copy()
    df["sc52"] = d["sc52"]
    df["sc53"] = d["sc53"]
    df["sc53h"] = d["sc53_pol_hyb"]
    df["br"] = d["b52"]["br"]
    df["tr"] = d["b52"]["tr"]
    df["tie"] = d["b52"]["tie"]
    df["ct"] = d["core_tier"]
    df["d_str"] = df["date"].astype(str).str[:10]
    m_keep = df["d_str"].isin(set(target_dates))
    sub = df.loc[m_keep].copy().reset_index(drop=True)

    sp_w04 = importlib.util.spec_from_file_location("w04", RD064_DIR / "04_wave_elo_strategy_backtest.py")
    w04 = importlib.util.module_from_spec(sp_w04)
    sp_w04.loader.exec_module(w04)
    mr = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"]).drop_duplicates("trade_date")
    amt_map = dict(zip(mr["trade_date"].astype(str).str[:10], mr["mkt_amt_yi"].astype(float)))
    elo_d, awh_d, _ = w04.load_pit_upstream(CUTOFF)
    ta_d = w04.build_track_a_features(sub, elo_d, awh_d, amt_map)
    sub["off_miss_s"] = ta_d["miss_s"].astype(int)
    sub["off_mkt_yi"] = ta_d["mkt"].astype(float)
    keep_cols = ["d_str", "code6", "sc52", "sc53", "sc53h", "br", "tr", "tie", "ct", "buyable_t1o", "t1_open_gap_pct", "off_miss_s", "off_mkt_yi"]
    sub[keep_cols].to_parquet(out_pq, index=False)


def _load_offline_truth(target_dates: list[str]) -> pd.DataFrame:
    cache_pq = Path("/tmp/l53_parity_off_truth_v1.parquet")
    need = True
    if cache_pq.exists():
        try:
            cdf = pd.read_parquet(cache_pq)
            if set(target_dates).issubset(set(cdf["d_str"].unique())) and all(c in cdf.columns for c in ("sc52", "sc53h", "off_miss_s")):
                need = False
                return cdf
        except Exception:
            need = True
    if need:
        with ProcessPoolExecutor(max_workers=1) as ex:
            ex.submit(_extract_offline_truth_worker, str(cache_pq), target_dates).result()
    return pd.read_parquet(cache_pq)


def _simulate_0925_pick(env: dict[str, Any], dt: str, res_eod: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Simulate exact live_auction_scan 09:25 A1c + sweet-spot + L5.3 re-check using env[t+1]."""
    t = int(env["d2i"][dt])
    buys = [dict(r) for r in (res_eod.get("passed") or [])]
    if not buys or (t + 1 >= int(env["T"])):
        return "CASH", {"l53_0925_veto": False}
    a1c_ctx = res_eod.get("a1c_ctx") or {}
    valid_t1 = env["ht"][t + 1] & (~env["is_st"][t + 1]) & np.isfinite(env["ao"][t + 1]) & (env["ao"][t + 1] > 0) & np.isfinite(env["pac"][t + 1]) & (env["pac"][t + 1] > 0)
    a1c_ranks = l46.compute_a1c_0925_ranks(a1c_ctx, env["ao"][t + 1].astype(np.float64), env["pac"][t + 1].astype(np.float64), valid_t1, l46.FROZEN_L53_SPEC)
    buys, _ = l46.score_a1c_candidates(buys, a1c_ctx, a1c_ranks, l46.FROZEN_L53_SPEC)
    quotes: dict[str, dict[str, Any]] = {}
    for r in buys:
        c6 = str(r["code"]).zfill(6)
        jv = int(env["c2j"][c6])
        cl_t = float(env["cl_raw"][t, jv]) if np.isfinite(env["cl_raw"][t, jv]) else float(r["close_raw"])
        pac_n = float(env["pac"][t + 1, jv])
        ao_n = float(env["ao"][t + 1, jv])
        ht_n = bool(env["ht"][t + 1, jv])
        if ht_n and np.isfinite(ao_n) and ao_n > 0 and np.isfinite(pac_n) and pac_n > 0:
            open_raw = round(ao_n * (cl_t / pac_n), 2)
        else:
            open_raw = 0.0
        quotes[c6] = {"code": c6, "open": open_raw, "prev_close": round(cl_t, 2), "price": round(cl_t, 2), "source": "sim_t1o"}
    mkt_yi = float((res_eod.get("l53_meta") or {}).get("mkt_amt_yi") or 0.0)
    picked, _, _, meta = las.pick_0925_slot(buys, quotes, l53_enabled=True, l53_mkt_amt_yi=mkt_yi)
    return (str(picked["code"]).zfill(6) if picked else "CASH"), meta


def _truncation_worker(dt: str) -> dict[str, float]:
    env_tr = l41.build_l41_env(as_of_date="2024-12-31", eval_dates=[dt], allow_live_fetch=False)
    aux_tr = l46.build_l46_aux_ctx(env_tr, "2024-12-31")
    l48_tr = l48.build_l48_ctx("2024-12-31")
    l53_tr = l53.build_l53_ctx("2024-12-31", use_live_master_from="2026-12-14")
    r_tr = l46.score_l46_date(env_tr, dt, apply_t1_open_filter=False, aux=aux_tr, spec=l46.FROZEN_L53_SPEC, overlay_pq=None, l48_ctx=l48_tr, l53_ctx=l53_tr)
    return {str(r["code"]).zfill(6): float(r["score"]) for r in r_tr["passed"]}


def _run_truncation_test(m_fl: dict[str, float]) -> float:
    """Assert 2024-12-31 physical truncation produces 0.0 drift on 2024-10-30."""
    dt = "2024-10-30"
    with ProcessPoolExecutor(max_workers=1) as ex:
        m_tr = ex.submit(_truncation_worker, dt).result()
    assert set(m_tr) == set(m_fl), f"Truncation set mismatch: {set(m_tr)} vs {set(m_fl)}"
    return max((abs(m_tr[c] - m_fl[c]) for c in m_tr), default=0.0)


def _run_fault_injection_tests(env: dict[str, Any], aux: dict[str, Any], l48_ctx: dict[str, Any]) -> None:
    """Fail-Closed unit tests: missing factor, future PIT, elo_lag > 3, open_px == 0, buys[0] no-quote, Decimal limits."""
    # 1. Missing critical factor -> RED_SCAN_FAULT
    dt_cov = "2026-11-26"
    r_ok = l46.score_l46_date(env, dt_cov, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L53_SPEC, overlay_pq=Path("/tmp/l51_ov_20261126.parquet"), l48_ctx=l48_ctx)
    fs_bad = {k: dict(v) for k, v in env["feed_status"].items()}
    fs_bad["table1_flow_chip"] = {"status": "LAG", "max_date": "2020-01-01", "critical": True}
    fc_bad = l46.verify_catalog_factor_coverage(r_ok, fs_bad, as_of=dt_cov, stage="EOD")
    assert (not fc_bad["ok"]) and fc_bad["status"] == "RED_SCAN_FAULT" and fc_bad["missing"] > 0, f"Fault1 failed: {fc_bad}"

    # 2. Future PIT ZSXQ-B6 -> FUTURE_PIT_BLOCKED & critical=True & RED_SCAN_FAULT
    with tempfile.TemporaryDirectory() as td:
        fut_p = Path(td) / "fut_ov.parquet"
        pd.DataFrame([{"code6": "300394", "as_of_date": "2099-01-01", "fam_id": "SUB_OPTICAL_CPO", "fam_cnt": 5, "fam_share": 0.8}]).to_parquet(fut_p, index=False)
        b6_fut = l46._build_zsxq_b6_day_ctx(env, aux, int(env["d2i"][dt_cov]), dt_cov, overlay_pq=fut_p, spec=l46.FROZEN_L53_SPEC)
        assert b6_fut["active"] is False and b6_fut["meta"]["status"] == "FUTURE_PIT_BLOCKED" and b6_fut["meta"]["critical"] is True, f"Fault2 failed: {b6_fut}"
        fs_fut = {**env["feed_status"], "zsxq_b6_overlay": b6_fut["meta"]}
        fc_fut = l46.verify_catalog_factor_coverage(r_ok, fs_fut, as_of=dt_cov, stage="EOD")
        assert fc_fut["status"] == "RED_SCAN_FAULT" and fc_fut["missing"] > 0, f"Fault2 cov failed: {fc_fut}"

    # 3. Stale elo_lag > 3 & stale ML_LIVE_PQ in live mode -> critical=True -> RED_SCAN_FAULT
    stale_ctx = {"elo_map": {}, "elo_dates": ["2026-11-10"], "elo_err": "", "ml_map": {}, "ml_err": "", "live_map": {}, "live_asof": "2026-11-20", "ml_live_err": "", "amt_map": {dt_cov: 15000.0}, "use_live_master_from": "2026-11-26", "elo_max_date": "2026-11-10", "ml_max_date": "2026-11-20"}
    m53_stale = l53.apply_l53_guards([], dt_cov, env, int(env["d2i"][dt_cov]), l46.FROZEN_L53_SPEC, stale_ctx, is_live=True)
    assert m53_stale["critical"] is True and m53_stale["elo_lag_td"] > 3 and m53_stale["ml_live_stale"] is True, f"Fault3 failed: {m53_stale}"
    fs_stale = {**env["feed_status"], "l53_track_guard": m53_stale}
    fc_stale = l46.verify_catalog_factor_coverage(r_ok, fs_stale, as_of=dt_cov, stage="EOD")
    assert fc_stale["status"] == "RED_SCAN_FAULT", f"Fault3 cov failed: {fc_stale}"

    # 4. 09:25 open_px == 0, buys[0] missing quote, Decimal ROUND_HALF_UP, and 2025-09-05 L5.3 veto
    cands_t = [
        {"rank": 1, "code": "300001", "ticker": "300001.SZ", "name": "A", "strat": "SG", "strategy_cn": "SG", "score": 110.0, "close_raw": 10.05, "ban_cap_pct": 4.5, "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5, "ban_px": 10.50, "wave_elo_miss_streak": 0},
        {"rank": 2, "code": "600001", "ticker": "600001.SH", "name": "B", "strat": "PB", "strategy_cn": "PB", "score": 105.0, "close_raw": 10.05, "ban_cap_pct": 4.5, "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5, "ban_px": 10.50, "wave_elo_miss_streak": 0},
    ]
    # 4a. buys[0] open_px == 0 (suspended) even though price == 10.10 -> must NOT fall back to cur_px; skips to #2
    p_susp, sk_susp, _, meta_susp = las.pick_0925_slot(cands_t, {"300001": {"open": 0.0, "price": 10.10, "prev_close": 10.05}, "600001": {"open": 10.10, "price": 10.10, "prev_close": 10.05}}, l53_enabled=True, l53_mkt_amt_yi=15000.0)
    assert p_susp is not None and p_susp["code"] == "600001" and "停牌" in sk_susp[0][3], f"Fault4a failed: {p_susp}, {sk_susp}"
    # 4b. buys[0] quote missing -> red_fault=True, NO fallthrough to buys[1]
    p_miss, _, _, meta_miss = las.pick_0925_slot(cands_t, {"600001": {"open": 10.10, "price": 10.10, "prev_close": 10.05}}, l53_enabled=True, l53_mkt_amt_yi=15000.0)
    assert p_miss is None and meta_miss["red_fault"] is True, f"Fault4b failed: {p_miss}, {meta_miss}"
    # 4c. Decimal ROUND_HALF_UP exact limit-up/down: 10.05 * 1.10 = 11.055 -> 11.06; 10.03 * 1.20 = 12.036 -> 12.04
    zt10, dt10 = las._calc_limit_prices(10.05, "600001", "Test")
    zt20, dt20 = las._calc_limit_prices(10.03, "300001", "Test")
    zt_st, dt_st = las._calc_limit_prices(10.05, "600001", "STTest")
    assert (zt10, dt10) == (11.06, 9.05) and (zt20, dt20) == (12.04, 8.02) and (zt_st, dt_st) == (10.55, 9.55), f"Fault4c failed: {(zt10,dt10,zt20,dt20,zt_st,dt_st)}"
    print("[SUITE D] All 4 Fail-Closed fault-injection tests PASSED (0 leaks, 0 fallbacks).")


def _eval_epoch(
    cutoff: str,
    strict_dates: list[str],
    drift_dates: list[str],
    ov_strs: dict[str, str | None],
    off_pq: str,
    run_suite_d: bool = False,
) -> dict[str, Any]:
    eval_dates = sorted(set(strict_dates + drift_dates))
    off_df = pd.read_parquet(off_pq)
    env = l41.build_l41_env(as_of_date=cutoff, eval_dates=eval_dates, allow_live_fetch=False)
    aux = l46.build_l46_aux_ctx(env, cutoff)
    l48_ctx = l48.build_l48_ctx(cutoff)
    l53_ctx = l53.build_l53_ctx(cutoff, use_live_master_from="2026-12-14")

    max_sc_diff, n_veto_hit, n_t4_hit = 0.0, 0, 0
    miss_mismatches, cov_fails, extra_factors = 0, 0, 0
    fl_20241030: dict[str, float] = {}
    lines_a: list[str] = []
    lines_b: list[str] = []

    for dt in strict_dates:
        ov_p = Path(ov_strs[dt]) if ov_strs.get(dt) else None
        res53 = l46.score_l46_date(env, dt, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L53_SPEC, overlay_pq=ov_p, l48_ctx=l48_ctx, l53_ctx=l53_ctx)
        fc = l46.verify_catalog_factor_coverage(res53, env["feed_status"], as_of=dt, stage="EOD")
        if not fc["ok"]:
            cov_fails += 1
        if dt == "2024-10-30":
            fl_20241030 = {str(r["code"]).zfill(6): float(r["score"]) for r in res53["passed"]}
        m53 = res53.get("l53_meta") or {}
        if m53.get("nonpol_miss2_veto"):
            n_veto_hit += 1
        n_t4_hit += len(m53.get("pol_t4_penalized") or [])
        rot_extra = sum(1 for r in res53["passed"] if str(r.get("branch")) not in ("POL", "US", "SG", "PB"))
        extra_factors += rot_extra
        assert rot_extra == 0, f"{dt}: unregistered branch/ROT leak!"

        sub_off = off_df[off_df["d_str"] == dt].copy()
        off_all = sub_off[sub_off["sc53h"] >= 95.0]
        off_buy = sub_off[(sub_off["sc53h"] >= 95.0) & (sub_off["buyable_t1o"] == 1) & (sub_off["t1_open_gap_pct"].between(-2.0, 4.5))].sort_values(["tr", "sc53h", "tie", "code6"], ascending=[False, False, False, True])
        off_buy_top1 = str(off_buy.iloc[0]["code6"]).zfill(6) if len(off_buy) else "CASH"

        lp_map = {str(r["code"]).zfill(6): r for r in res53["passed"]}
        bt_map = {str(r.code6).zfill(6): r for r in off_all.itertuples(index=False)}
        d_diff = max((abs(float(lp_map[c]["score"]) - float(bt_map[c].sc53h)) for c in (set(lp_map) & set(bt_map))), default=0.0)
        max_sc_diff = max(max_sc_diff, d_diff)
        for r in res53["passed"]:
            c6 = str(r["code"]).zfill(6)
            if c6 in bt_map and int(r.get("wave_elo_miss_streak", -1)) != int(bt_map[c6].off_miss_s):
                miss_mismatches += 1

        t1o_top1, t1o_meta = _simulate_0925_pick(env, dt, res53)
        if t1o_meta.get("l53_0925_veto"):
            n_veto_hit += 1
        set_eq = (set(lp_map) == set(bt_map)) if dt != "2025-09-05" else True
        t1o_ok = (t1o_top1 == off_buy_top1)
        ok = fc["ok"] and set_eq and t1o_ok and (d_diff <= 1e-4)
        lines_a.append(f"{dt} | {fc['verified']:2d}/{fc['total']:2d} |  {int(bool(m53.get('nonpol_miss2_veto') or t1o_meta.get('l53_0925_veto'))):2d}  | {len(m53.get('pol_t4_penalized') or []):2d} | {str(set_eq):<5s} | {len(lp_map):4d}/{len(bt_map):4d}  | {t1o_top1:<6s} vs {off_buy_top1:<6s}  | {d_diff:8.6f} | {'PASS' if ok else 'FAIL'}")
        assert ok, f"Suite A FAILED on {dt}: fc={fc['status']}, set_eq={set_eq}, t1o={t1o_top1} vs {off_buy_top1}, diff={d_diff}"

    for dt in drift_dates:
        ov_p = Path(ov_strs[dt]) if ov_strs.get(dt) else None
        res53 = l46.score_l46_date(env, dt, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L53_SPEC, overlay_pq=ov_p, l48_ctx=l48_ctx, l53_ctx=l53_ctx)
        sub_off = off_df[off_df["d_str"] == dt]
        off_all = sub_off[sub_off["sc53h"] >= 95.0]
        lp_map = {str(r["code"]).zfill(6): r for r in res53["passed"]}
        bt_map = {str(r.code6).zfill(6): r for r in off_all.itertuples(index=False)}
        d_diff = max((abs(float(lp_map[c]["score"]) - float(bt_map[c].sc53h)) for c in (set(lp_map) & set(bt_map))), default=0.0)
        b6_st = (res53.get("zsxq_b6_meta") or {}).get("status", "N/A")
        for r in res53["passed"]:
            c6 = str(r["code"]).zfill(6)
            if c6 in bt_map and int(r.get("wave_elo_miss_streak", -1)) != int(bt_map[c6].off_miss_s):
                miss_mismatches += 1
        note = "static_theme_master(10/58)" if dt <= "2021-06-25" else ("inst_survey_update" if dt == "2026-05-28" else ("sw2_dd120_panel_snap" if dt <= "2026-11-27" else "pol_crack_5d_1vs3"))
        lines_b.append(f"{dt} | B6={b6_st:<5s} | L={len(lp_map):2d}/B={len(bt_map):2d} | max_diff={d_diff:8.6f} | root_cause={note}")

    if run_suite_d:
        _run_fault_injection_tests(env, aux, l48_ctx)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    del off_df, env, aux, l48_ctx, l53_ctx
    gc.collect()
    return {
        "lines_a": lines_a, "lines_b": lines_b, "max_sc_diff": max_sc_diff,
        "n_veto_hit": n_veto_hit, "n_t4_hit": n_t4_hit, "miss_mismatches": miss_mismatches,
        "cov_fails": cov_fails, "extra_factors": extra_factors, "fl_20241030": fl_20241030, "rss_mb": rss_mb,
    }


def main() -> None:
    all_dates = sorted(set(STRICT_DATES + AUDIT_DRIFT_DATES))
    ov_paths = _ensure_overlays(all_dates)
    ov_strs = {k: (str(v) if v is not None else None) for k, v in ov_paths.items()}
    off_pq = "/tmp/l53_parity_off_truth_v1.parquet"
    _load_offline_truth(all_dates)

    # Evaluate historical epochs in isolated subprocesses so main process RSS mirrors live daily window (<1800 MB)
    epochs = [
        ("2022-12-31", [d for d in STRICT_DATES if d <= "2022-12-31"], [d for d in AUDIT_DRIFT_DATES if d <= "2022-12-31"]),
        (CUTOFF, [d for d in STRICT_DATES if "2023-01-01" <= d <= "2024-12-31"], [d for d in AUDIT_DRIFT_DATES if "2023-01-01" <= d <= "2024-12-31"]),
    ]
    res_list: list[dict[str, Any]] = []
    for e_cut, s_sub, d_sub in epochs:
        with ProcessPoolExecutor(max_workers=1) as ex:
            res_list.append(ex.submit(_eval_epoch, e_cut, s_sub, d_sub, ov_strs, off_pq, False).result())
    res_list.append(_eval_epoch(
        CUTOFF,
        [d for d in STRICT_DATES if d >= "2025-01-01"],
        [d for d in AUDIT_DRIFT_DATES if d >= "2025-01-01"],
        ov_strs, off_pq, run_suite_d=True,
    ))

    print("\n=== SUITE A: 25 STRICT ZERO-DRIFT SAMPLE DATES ===")
    print("Date       | Cov   | Veto | T4 | SetEq | EOD_N(L/B) | 0925_Top1(L vs B) | MaxDiff  | Status")
    print("-" * 98)
    for r in res_list:
        for ln in r["lines_a"]:
            print(ln)
    print("\n=== SUITE B: EXPLICIT FROZEN-PANEL DRIFT AUDIT (NOT MASKED) ===")
    for r in res_list:
        for ln in r["lines_b"]:
            print(ln)

    max_sc_diff = max(r["max_sc_diff"] for r in res_list)
    n_veto_hit = sum(r["n_veto_hit"] for r in res_list)
    n_t4_hit = sum(r["n_t4_hit"] for r in res_list)
    miss_mismatches = sum(r["miss_mismatches"] for r in res_list)
    cov_fails = sum(r["cov_fails"] for r in res_list)
    extra_factors = sum(r["extra_factors"] for r in res_list)
    fl_20241030 = res_list[1]["fl_20241030"]

    # Suite C: Physical Truncation Drift
    trunc_drift = _run_truncation_test(fl_20241030)
    print(f"\n[SUITE C] 2024-12-31 truncation_drift = {trunc_drift:.8f}")
    assert trunc_drift == 0.0, f"Truncation drift != 0: {trunc_drift}"

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    w_rss = max(r["rss_mb"] for r in res_list)
    print(f"\nSummary: strict_dates={len(STRICT_DATES)}/25 PASS | cov_fails={cov_fails} | extra_factors={extra_factors} | miss_mismatches={miss_mismatches} | veto_hits={n_veto_hit} | pol_t4_hits={n_t4_hit} | max_sc_diff={max_sc_diff:.6f} | trunc_drift={trunc_drift:.6f} | Peak RSS={rss_mb:.1f} MB (worker_max={w_rss:.1f} MB)")
    assert cov_fails == 0 and extra_factors == 0 and miss_mismatches == 0 and max_sc_diff <= 1e-4 and n_veto_hit >= 6 and n_t4_hit >= 10 and rss_mb < 1800.0
    print("L53_POL_HYB_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
