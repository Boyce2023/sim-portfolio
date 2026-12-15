#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""test_s5_regime_engine.py — Strict parity & latency verification for s5_regime_engine.py."""
from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
SIM_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import s5_regime_engine as s5  # noqa: E402

AUTH_PQ = SIM_DIR / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
AUDIT_CSV = SIM_DIR / "backtests_astock/rd_s5_3tier_nopromote_20261214/gate5_s5/s5_redteam_pit_audit.csv"
TRACK1_DIFFS_CSV = SIM_DIR / "backtests_astock/rd_s5_3tier_nopromote_20261214/gate5_s5/track1_trade_diffs.csv"
PROTO_A_PQ = SIM_DIR / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2/proto_a_candidates.parquet"


def test_syntax_and_constants() -> None:
    src = (SCRIPTS_DIR / "s5_regime_engine.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "yfinance" not in sys.modules
    assert set(s5.STRATEGY_EFFECTIVE_PERIODS.keys()) == {
        "s_main9_s5", "s_5ban", "s_duli_kayidong", "s_duli_20cm", "s_abn12",
        "s_duli_4b", "s_proto_a_3to4_watch", "s_core30_ma5_watch",
    }
    print("[PASS] ast.parse + D12 + STRATEGY_EFFECTIVE_PERIODS")


def test_turnover_regime() -> None:
    # Check 2026-12-02 (1.8181T), 2026-12-03 (1.6281T), 2026-12-09 (1.4217T), 2026-12-10 (1.6672T), 2026-12-11 (1.7141T)
    # Plus <1.3T (2025-06-05 = 1.2899T) and >=2.0T (2026-03-18 = 2.0456T) and >=2.2T (2026-02-04 = 2.4803T)
    expected = {
        "2025-06-05": ("<1.3T", 0.0, 0.0, False, False, False, False),
        "2026-12-03": ("[1.3T,1.7T)", 0.5, 0.5, True, False, False, True),
        "2026-12-10": ("[1.3T,1.7T)", 0.5, 0.5, True, False, False, True),
        "2026-12-11": ("[1.7T,2.0T)", 1.0, 1.0, True, True, False, True),
        "2026-03-18": (">=2.0T", 1.0, 1.5, True, True, True, True),
        "2026-02-04": (">=2.0T", 1.0, 1.5, False, True, True, True),
    }
    for dt, (tl, w10, w15, b5, d20, d4, s1c) in expected.items():
        r = s5.get_s5_turnover_regime(dt)
        assert r["tier_label"] == tl, (dt, r)
        assert r["w_05_10_10"] == w10 and r["w_05_10_15"] == w15, (dt, r)
        assert r["s5ban_vol_ok"] is b5 and r["kayidong_vol_ok"] is b5 and r["duli20cm_vol_ok"] is d20, (dt, r)
        assert r["duli4b_overheat_warn"] is d4 and r["s1c_active"] is s1c, (dt, r)
    print("[PASS] get_s5_turnover_regime across all 4 tiers & >=2.2T guardrail")


def test_live_features_parity_and_latency() -> None:
    audit = pd.read_csv(AUDIT_CSV, dtype={"code6": str})
    t1 = audit[audit["track"] == "Track1"][["sig_date", "buy_date", "code6", "name"]].drop_duplicates()
    # Add 2026-12-03, 2026-12-10, 2026-12-11 checks (sig_date -> buy_date in AUTH_PQ)
    extra = pd.DataFrame([
        {"sig_date": "2026-12-02", "buy_date": "2026-12-03", "code6": "002969", "name": "嘉美包装"},
        {"sig_date": "2026-12-02", "buy_date": "2026-12-03", "code6": "000525", "name": "红太阳"},
        {"sig_date": "2026-12-03", "buy_date": "2026-12-04", "code6": "000525", "name": "红太阳"},
        {"sig_date": "2026-12-09", "buy_date": "2026-12-10", "code6": "601579", "name": "会稽山"},
        {"sig_date": "2026-12-09", "buy_date": "2026-12-10", "code6": "002969", "name": "嘉美包装"},
        {"sig_date": "2026-12-10", "buy_date": "2026-12-11", "code6": "002969", "name": "嘉美包装"},
        {"sig_date": "2026-12-10", "buy_date": "2026-12-11", "code6": "603191", "name": "望变电气"},
        {"sig_date": "2026-12-10", "buy_date": "2026-12-11", "code6": "301287", "name": "康力源"},
    ])
    cases = pd.concat([t1, extra], ignore_index=True).drop_duplicates(["sig_date", "buy_date", "code6"])
    auth_df = pq.read_table(
        AUTH_PQ,
        columns=["date", "code6", "auth_tape_nonfin_score", "rev_top1_kpl_corr_20d", "mainop_match_rev_pct", "kpl_primary_plate"],
        filters=[("code6", "in", sorted(cases["code6"].unique())), ("date", "in", sorted(cases["buy_date"].unique()))],
    ).to_pandas()
    auth_lu = {(r["date"], r["code6"]): r for r in auth_df.to_dict("records")}

    # Measure TRUE cold call latency on 2026-12-11 with live cache candidates
    s5._CAL_CACHE.clear(); s5._KPL_CACHE.clear(); s5._SW2_CACHE.clear()
    s5._TOX_CACHE.clear(); s5._SFC_WIN_CACHE.clear()
    t_cold0 = time.perf_counter()
    res_1211 = s5.compute_live_s5_features("2026-12-11", ["603191", "000812", "301287", "688798"])
    cold_sec = time.perf_counter() - t_cold0
    t_warm0 = time.perf_counter()
    _ = s5.compute_live_s5_features("2026-12-11", ["603191", "000812", "301287", "688798"])
    warm_sec = time.perf_counter() - t_warm0
    assert cold_sec < 1.5, f"Cold call latency {cold_sec:.3f}s >= 1.5s!"
    assert len(res_1211) == 4 and np.isfinite(res_1211["603191"]["auth_tape_nonfin_score"])

    max_err = {"auth_tape_nonfin_score": 0.0, "rev_top1_kpl_corr_20d": 0.0, "mainop_match_rev_pct": 0.0}
    for sd, grp in cases.groupby("sig_date"):
        live_map = s5.compute_live_s5_features(str(sd), grp["code6"].tolist())
        for r in grp.itertuples(index=False):
            st = auth_lu[(r.buy_date, r.code6)]
            lv = live_map[r.code6]
            for col in max_err:
                vs, vl = st[col], lv[col]
                if pd.isna(vs) and (vl is None or np.isnan(vl)):
                    err = 0.0
                else:
                    err = abs(float(vs) - float(vl))
                max_err[col] = max(max_err[col], err)
                assert err < 1e-3, f"PARITY FAIL {sd}->{r.buy_date} {r.code6} {col}: static={vs} live={vl} err={err}"
            assert str(st["kpl_primary_plate"] or "") == lv["kpl_primary_plate"], (sd, r.code6, st["kpl_primary_plate"], lv["kpl_primary_plate"])

    # Also test kpl_plates_by_code injection + early-2021 short-window safety
    ov = s5.compute_live_s5_features("2026-12-11", ["603191"], kpl_plates_by_code={"603191": ["智能电网"]})
    assert ov["603191"]["kpl_primary_plate"] != ""
    r_21 = s5.compute_live_s5_features("2021-02-01", ["000001"])
    assert np.isfinite(r_21["000001"]["auth_tape_nonfin_score"])
    print(f"[PASS] Parity across {len(cases)} rows: max_err={max_err} | cold={cold_sec:.3f}s, warm={warm_sec:.4f}s")


def test_nopromote_and_s1c_and_protoa() -> None:
    # 1. NO_PROMOTE Gate 5 parity on key ANC / REF3 / E02 cases
    # 002969 嘉美包装 (2025-06-05): mkt=1.2899T (<1.3T), w=0.0 -> no penalty in 3-tier switch!
    r_jm = s5.apply_s5_2to3_rank1("002969", 95.0, "2025-06-05")
    assert r_jm["anc_hit"] is True and r_jm["delta_anc"] == 0.0 and r_jm["s5_passed"] is True
    # 603060 国检集团 (2026-04-24): mkt=2.6408T, ANC hit -> -10, blocks score in [90, 99.9]
    r_gj = s5.apply_s5_2to3_rank1("603060", 95.0, "2026-04-24")
    assert r_gj["anc_hit"] is True and r_gj["delta_anc"] == -10.0 and r_gj["no_promote_blocked"] is True
    # 002748 世龙实业 (2026-11-16): mkt=1.4768T ([1.3,1.7)), w=0.5, ANC hit -> -5.0
    r_sl = s5.apply_s5_2to3_rank1("002748", 92.0, "2026-11-16")
    assert r_sl["anc_hit"] is True and r_sl["delta_anc"] == -5.0 and r_sl["no_promote_blocked"] is True
    # 600425 青松建化 (2025-08-11): mkt=1.8259T ([1.7,2.0)), w=1.0, ANC=False, REF3=True (0.7841>=0.7319) -> -10.0
    r_qs = s5.apply_s5_2to3_rank1("600425", 95.0, "2025-08-11")
    assert r_qs["anc_hit"] is False and r_qs["ref3_hit"] is True and r_qs["delta_ref3"] == -10.0 and r_qs["no_promote_blocked"] is True
    # 688223 晶科能源 (2026-02-04): mkt=2.4803T (>=2.0T), w=1.5, E02=0.9464 -> delta=-12.0
    r_jk = s5.apply_s5_l4_rank1("688223", 78.0, "2026-02-04")
    assert abs(r_jk["delta_e02"] - (-12.0)) < 1e-6 and r_jk["no_promote_blocked"] is True
    # 300042 朗科科技 (2026-03-18): mkt=2.0456T (>=2.0T), w=1.5, E02=0.2432 (>=0.1864) -> delta=-12.0
    r_lk = s5.apply_s5_l4_rank1("300042", 75.0, "2026-03-18")
    assert abs(r_lk["delta_e02"] - (-12.0)) < 1e-6 and r_lk["no_promote_blocked"] is True
    # Additional Track1 Gate5 checks: 002622(ANC+REF3), 002141(ANC), 603663(<1.3T no-op), 300937(tiny E02 keep), 2026-12-11 live
    r_hc = s5.apply_s5_2to3_rank1("002622", 95.0, "2024-10-08")
    assert r_hc["anc_hit"] is True and r_hc["ref3_hit"] is True and r_hc["delta_anc"] == -10.0 and r_hc["delta_ref3"] == -10.0
    r_xf = s5.apply_s5_2to3_rank1("002141", 95.0, "2026-07-06")
    assert r_xf["anc_hit"] is True and r_xf["ref3_hit"] is False and r_xf["no_promote_blocked"] is True
    r_sx = s5.apply_s5_2to3_rank1("603663", 95.0, "2021-12-14")
    assert r_sx["anc_hit"] is True and r_sx["delta_anc"] == 0.0 and r_sx["s5_passed"] is True
    r_yy = s5.apply_s5_l4_rank1("300937", 75.0, "2026-07-14")
    assert r_yy["delta_e02"] > -0.5 and r_yy["s5_passed"] is True and r_yy["no_promote_blocked"] is False
    r_sj = s5.apply_s5_2to3_rank1("000812", 95.0, "2026-12-11")
    assert r_sj["anc_hit"] is False and r_sj["ref3_hit"] is True and r_sj["delta_ref3"] == -10.0 and r_sj["no_promote_blocked"] is True
    r_aw = s5.apply_s5_l4_rank1("688798", 75.0, "2026-12-11")
    assert abs(r_aw["delta_e02"] - (-8.0)) < 1e-6 and r_aw["no_promote_blocked"] is True

    # 2. Check ALL S1c trades from Gate 5 audit + clean negative control (603191) + 603232
    s1c_cases = [
        ("002354", "2022-02-24", "2022-02-23", None, False, True),
        ("002292", "2023-06-02", "2023-06-01", None, False, True),
        ("002896", "2023-08-30", "2023-08-29", None, False, True),
        ("001339", "2025-03-05", "2025-03-04", None, True, True),
        ("600850", "2026-05-19", "2026-05-18", None, True, True),
        ("002297", "2026-09-03", "2026-09-02", None, True, True),
        ("002313", "2026-11-11", "2026-11-10", None, True, True),
        ("603191", "2026-12-11", "2026-12-10", None, True, False),
        ("603232", "2026-12-14", "2026-12-11", "2026-12-15", True, True),
    ]
    for c6, bd, bsd, chk, exp_act, exp_def in s1c_cases:
        res_s1c = s5.check_s5_1to2_s1c_flag(c6, bd, bsd, check_date=chk)
        assert res_s1c["s1c_active"] is exp_act, (c6, res_s1c)
        assert res_s1c["strict_cleaned_defect"] is exp_def, (c6, res_s1c)
        assert res_s1c["s1c_watch_active"] is (exp_act and exp_def), (c6, res_s1c)

    # 3. Check Proto A PA1 parity against ALL 14 2026H2 hits in proto_a_candidates.parquet + Dec dates
    pa = pd.read_parquet(PROTO_A_PQ)
    pa1 = pa[(pa["buy_date"] >= "2026-07-01") & (pa["mr_amt_surge_20d"] >= 1.8) & (~pa["sig_yizi"])]
    by_sd = pa1.groupby("sig_date")
    for sd, grp in by_sd:
        bd = str(grp.iloc[0]["buy_date"])[:10]
        res_pa = s5.scan_proto_a_3to4_watch(str(sd)[:10], bd)
        got = {x["code6"] for x in res_pa["candidates"]}
        exp = {str(c).zfill(6) for c in grp["code6"]}
        assert got == exp, f"ProtoA mismatch {sd}: got={got} exp={exp}"
        cli_s = s5.format_proto_a_cli(res_pa)
        assert "2026年7月后有效 · 零资金观察至2027Q1末" in cli_s
    for sd, bd in [("2026-12-02", "2026-12-03"), ("2026-12-09", "2026-12-10"), ("2026-12-10", "2026-12-11"), ("2026-12-11", "2026-12-14")]:
        r_pa = s5.scan_proto_a_3to4_watch(sd, bd)
        assert r_pa["watch_only"] is True and r_pa["capital_alloc"] == 0.0
    print("[PASS] NO_PROMOTE (ANC/REF3/E02 + negative controls) + S1c (9/9) + ProtoA (12 dates / 14 hits 100% match)")


if __name__ == "__main__":
    test_syntax_and_constants()
    test_turnover_regime()
    test_live_features_parity_and_latency()
    test_nopromote_and_s1c_and_protoa()
    print("[ALL TESTS PASSED]")
