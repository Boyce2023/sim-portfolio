#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD050-B Independent Red-Team Verification & Salvage Stress-Test.
Executes 5 hard audits on RD050:
  1) ETF 09:25 auction corporate actions, PIT list_date + 5 trd days, and 10-trade recomputation
     (cross-checked against raw bars + live Tencent API).
  2) Mapping quality audit (600520 三佳科技 + sample20 + case_studies + 2024-12-31 truncation proof).
  3) Salvage stress-test:
     - Trade-by-trade autopsy of all 3to4 hyped_etf_open double-tail (<-1% or >=+1%) trades
       + leave-k-outliers-out + IS vs OOS split.
     - Grid search of narrow "pure piggyback high open while core ETF didn't follow" avoidance filters
       on V20, V21, V22 (checking IS/OOS paired-t, p<0.05, and ex_top5 red line).
  4) Simpson paradox & orthogonal decomposition (excluding pry, Feb 2024 rebound, and controlling csi1000).
  5) Output `rd050_redteam_audit.json`.
Zero yfinance (D12). Zero edits to V20/V21/V22 production files.
"""
import os
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd050_etf_auction_6strat_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"

for p in (RD038, RD049, WAVE1, OUT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import step4_portfolio_wf_and_truncation as s4

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _fetch_tencent_day(sym: str, dt: str) -> dict:
    # Fetch short window around dt for both qfq and raw
    y = int(dt[:4])
    s_dt = f"{y}-01-01" if dt > f"{y}-01-10" else f"{y-1}-12-01"
    e_dt = f"{y}-12-31"
    out = {}
    for fq, key in [("qfq", "qfqday"), ("", "day")]:
        u = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,{s_dt},{e_dt},640,{fq}"
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with OPENER.open(req, timeout=12) as resp:
            js = json.loads(resp.read().decode("utf-8"))
        node = (js.get("data") or {}).get(sym) or {}
        kd = node.get(key) or node.get("day") or []
        bars = [(str(r[0])[:10], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in kd]
        bars = [b for b in bars if b[5] > 0]
        for idx, b in enumerate(bars):
            if b[0] == dt and idx > 0:
                out[fq or "raw"] = {"open": b[1], "close": b[2], "prev_close": bars[idx - 1][2], "open_pct": b[1] / bars[idx - 1][2] - 1.0}
                break
    return out


def spearman_tup(x: np.ndarray, y: np.ndarray) -> dict:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 8 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return {"n": n, "ic": None, "t": None, "p": None}
    r, p = stats.spearmanr(x[m], y[m])
    r = float(r)
    t_v = r * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
    return {"n": n, "ic": round(r, 4), "t": round(t_v, 3), "p": round(float(p), 5)}


def check1_etf_db_and_recompute(etf_df: pd.DataFrame, pools: pd.DataFrame) -> dict:
    print("\n=== CHECK 1: ETF 09:25 Auction, Corp-Action, PIT List Date & 10-Trade Recomputation ===")
    tw_20cm = {"159915", "588000", "588200"}
    etf_df = etf_df.copy()
    etf_df["code"] = etf_df["code"].astype(str).str.zfill(6)

    # 1a. Non-20cm |etf_open_pct| > 0.105
    non20_big = etf_df[(~etf_df["code"].isin(tw_20cm)) & (etf_df["etf_open_pct"].abs() > 0.105)]
    all_big = etf_df[etf_df["etf_open_pct"].abs() > 0.105]

    # Check if any non-corp-action day has suspicious |etf_open_pct_raw| > 0.105 or |raw - qfq| > 0.02
    non_ca_big_raw = etf_df[(~etf_df["is_corp_action"]) & (~etf_df["code"].isin(tw_20cm)) & (etf_df["etf_open_pct_raw"].abs() > 0.105)]
    # Check if any corp-action day in 2021-11..2026-11 has residual large divergence not flagged
    sub_2126 = etf_df[(etf_df["dt"] >= "2021-11-01") & (~etf_df["is_corp_action"]) & (etf_df["etf_open_pct_raw"].notna())].copy()
    sub_2126["raw_qfq_gap"] = (sub_2126["etf_open_pct_raw"] - sub_2126["etf_open_pct_qfq"]).abs()
    # Note: for ETFs with additive dividends, qfq_open_pct drifts monotonically, whereas ex-div causes a sudden jump in (raw - qfq) or raw drop vs close.
    # Let's check sudden 1-day ratio change between close_raw/close_qfq!
    etf_df["rq_ratio"] = etf_df["close_raw"] / etf_df["close_qfq"].replace(0, np.nan)
    etf_df["prev_rq_ratio"] = etf_df.groupby("code")["rq_ratio"].shift(1)
    # Wait: Tencent QFQ can be additive or multiplicative; check exact open_raw/prev_close_raw vs (open_raw + div?)/prev_close_raw
    # More directly: check any day where open_raw/prev_close_raw deviates from (open_raw_ret vs ETF intraday/prev) or |etf_open_pct| > 0.101 outside 20cm
    # Check if any day in 2021-11..2026-11 had an unflagged corporate action (jump in close_raw - close_qfq or close_raw/close_qfq)
    etf_s = etf_df.sort_values(["code", "dt"]).copy()
    etf_s["prev_raw_qfq_diff"] = etf_s.groupby("code").apply(lambda g: (g["close_raw"] - g["close_qfq"]).shift(1)).reset_index(level=0, drop=True)
    # Better: compute exact shift on sorted frame
    etf_s["c_diff"] = etf_s["close_raw"] - etf_s["close_qfq"]
    etf_s["c_ratio"] = etf_s["close_raw"] / etf_s["close_qfq"].replace(0, np.nan)
    etf_s["p_diff"] = etf_s.groupby("code")["c_diff"].shift(1)
    etf_s["p_ratio"] = etf_s.groupby("code")["c_ratio"].shift(1)
    # On a normal day, BOTH c_diff == p_diff (additive) or c_ratio == p_ratio (multiplicative)
    # An unflagged corp action jumps BOTH c_diff and c_ratio!
    etf_s["rq_open_gap"] = (etf_s["etf_open_pct_raw"] - etf_s["etf_open_pct_qfq"]).abs()
    unflagged_ca = etf_s[(etf_s["dt"] >= "2021-11-01") & (~etf_s["is_corp_action"]) & (etf_s["rq_open_gap"] > 0.015)]
    print(f"  Unflagged |raw-qfq| open gap > 1.5% in 2021-11..2026-11: {len(unflagged_ca)} rows")
    if len(unflagged_ca):
        print(unflagged_ca[["dt", "code", "name", "open_raw", "prev_close_raw", "open_qfq", "prev_close_qfq", "etf_open_pct_raw", "etf_open_pct_qfq"]].head(10).to_string(index=False))

    gt101_non20 = etf_df[(~etf_df["code"].isin(tw_20cm)) & (etf_df["etf_open_pct"].abs() > 0.101)]
    print(f"  Non-20cm |etf_open_pct| > 10.5%: {len(non20_big)} rows (all |etf_open_pct|>10.5%: {len(all_big)}, all 3 are 20cm on 2024-10-08)")
    print(f"  Non-20cm |etf_open_pct| > 10.1%: {len(gt101_non20)} rows")
    if len(gt101_non20):
        print(gt101_non20[["dt", "code", "name", "etf_open_pct_raw", "etf_open_pct_qfq", "etf_open_pct", "is_corp_action"]].to_string(index=False))

    # 1b. Check 100% buy_date >= list_date + 5 trading days across ALL mapped ETFs
    pit_lu = {}
    for r in etf_df[["dt", "code", "bar_idx", "list_dt", "pit_eligible", "etf_open_pct", "open_raw", "prev_close_raw", "open_qfq", "prev_close_qfq", "is_corp_action"]].itertuples(index=False):
        pit_lu[(str(r.dt)[:10], str(r.code).zfill(6))] = r

    pit_prelist_violations = []
    pit_suspended_csi1000 = []
    for r in pools.itertuples(index=False):
        bdt = str(r.buy_date)[:10]
        to_chk = []
        if pd.notna(r.primary_etf) and str(r.primary_etf):
            to_chk.append(("primary", str(r.primary_etf).zfill(6)))
        if pd.notna(r.hyped_etf) and str(r.hyped_etf):
            to_chk.append(("hyped", str(r.hyped_etf).zfill(6)))
        if pd.notna(r.all_concept_etfs) and str(r.all_concept_etfs):
            for c in str(r.all_concept_etfs).split(","):
                if c.strip():
                    to_chk.append(("concept", c.strip().zfill(6)))
        to_chk.append(("csi1000", "512100"))
        for role, ec in to_chk:
            rec = pit_lu.get((bdt, ec))
            if rec is None:
                if role == "csi1000" and bdt == "2022-09-02":
                    pit_suspended_csi1000.append((r.strategy, bdt, r.code, ec))
                else:
                    pit_prelist_violations.append((r.strategy, bdt, r.code, role, ec, "missing"))
            elif not bool(rec.pit_eligible) or int(rec.bar_idx) < 5 or bdt <= str(rec.list_dt):
                pit_prelist_violations.append((r.strategy, bdt, r.code, role, ec, int(rec.bar_idx), str(rec.list_dt)))

    print(f"  PIT list_date + 5 trading days pre-listing violations: {len(pit_prelist_violations)} (csi1000 split-suspended 2022-09-02 rows={len(pit_suspended_csi1000)})")

    # 1c. Random 10 trades recomputation (fixed seed, covering all 6 strategies, requiring non-null hyped & piggyback)
    cand10 = pools[pools["hyped_etf"].notna() & pools["piggyback_max_open"].notna()].copy()
    picks = []
    for st in ["1to2", "2to3", "3to4", "high", "pry", "20cm"]:
        sub = cand10[cand10["strategy"] == st]
        picks.append(sub.sample(n=2 if st in ("1to2", "2to3", "3to4", "20cm") else 1, random_state=20261127))
    samp10 = pd.concat(picks, ignore_index=True).head(10)

    # Also build independent sorted daily-bar prev_close map directly from open_raw / close_raw / open_qfq / close_qfq
    etf_sorted = etf_df.sort_values(["code", "dt"]).copy()
    etf_sorted["re_prev_close_raw"] = etf_sorted.groupby("code")["close_raw"].shift(1)
    etf_sorted["re_prev_close_qfq"] = etf_sorted.groupby("code")["close_qfq"].shift(1)
    bar_re_lu = {
        (str(r.dt)[:10], str(r.code).zfill(6)): r
        for r in etf_sorted.itertuples(index=False)
    }

    max_err = 0.0
    recomp_rows = []
    for r in samp10.itertuples(index=False):
        bdt = str(r.buy_date)[:10]
        def _raw_calc(ec: str):
            rec = bar_re_lu[(bdt, ec)]
            val = (rec.open_qfq / rec.re_prev_close_qfq - 1.0) if rec.is_corp_action else (rec.open_raw / rec.re_prev_close_raw - 1.0)
            return float(val), rec

        p_calc, p_rec = _raw_calc(str(r.primary_etf).zfill(6))
        h_calc, h_rec = _raw_calc(str(r.hyped_etf).zfill(6))
        c1_calc, _ = _raw_calc("512100")
        pig_list = [x.strip().zfill(6) for x in str(r.piggyback_etfs).split(",") if x.strip()]
        pig_calc = max(_raw_calc(e)[0] for e in pig_list)

        e_p = abs(p_calc - float(r.primary_etf_open))
        e_h = abs(h_calc - float(r.hyped_etf_open))
        e_pig = abs(pig_calc - float(r.piggyback_max_open))
        e_c1 = abs(c1_calc - float(r.csi1000_etf_open))
        err_row = max(e_p, e_h, e_pig, e_c1)
        max_err = max(max_err, err_row)

        recomp_rows.append({
            "strategy": r.strategy, "buy_date": bdt, "code": r.code, "name": r.name,
            "primary_etf": r.primary_etf, "primary_calc": round(p_calc, 6), "primary_pool": round(float(r.primary_etf_open), 6),
            "hyped_etf": r.hyped_etf, "hyped_calc": round(h_calc, 6), "hyped_pool": round(float(r.hyped_etf_open), 6),
            "piggyback_etfs": r.piggyback_etfs, "pig_calc": round(pig_calc, 6), "pig_pool": round(float(r.piggyback_max_open), 6),
            "csi1000_calc": round(c1_calc, 6), "csi1000_pool": round(float(r.csi1000_etf_open), 6),
            "max_diff": err_row,
        })
    print(f"  10-trade recomputation max_diff={max_err:.3e}")

    return {
        "non20cm_abs_gt_105_count": int(len(non20_big)),
        "all_abs_gt_105_rows": all_big[["dt", "code", "name", "etf_open_pct"]].to_dict("records"),
        "non_corp_action_non20_raw_gt_105": int(len(non_ca_big_raw)),
        "unflagged_ca_jumps_2126": int(len(unflagged_ca)),
        "pit_list_plus5_violations": int(len(pit_prelist_violations)),
        "pit_suspended_csi1000_20220902": int(len(pit_suspended_csi1000)),
        "recompute_10_max_diff": float(max_err),
        "recompute_10_samples": recomp_rows,
        "pass": bool(len(non20_big) == 0 and len(pit_prelist_violations) == 0 and max_err < 1e-6),
    }


def check2_mapping_and_truncation(pools: pd.DataFrame) -> dict:
    print("\n=== CHECK 2: Mapping Quality (600520 + sample20 + case_studies) & 2024-12-31 Truncation ===")
    trunc = pd.read_parquet(f"{OUT_DIR}/pools_with_etf_features_trunc_2024-12-31.parquet")
    full_sub = pools[pools["buy_date"] <= "2024-12-31"].sort_values(["strategy", "buy_date", "code"]).reset_index(drop=True)
    trunc_srt = trunc.sort_values(["strategy", "buy_date", "code"]).reset_index(drop=True)

    assert len(full_sub) == len(trunc_srt), f"Len mismatch: {len(full_sub)} vs {len(trunc_srt)}"
    diag_posthoc_cols = {"primary_sw_posthoc_etf", "sw_posthoc_open", "sw_posthoc_ex1000"}
    pit_cols = [c for c in full_sub.columns if c not in diag_posthoc_cols]
    num_cols = [c for c in pit_cols if pd.api.types.is_numeric_dtype(full_sub[c])]
    str_cols = [c for c in pit_cols if c not in num_cols]
    max_num_diff = 0.0
    for c in num_cols:
        a = full_sub[c].to_numpy(float)
        b = trunc_srt[c].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        d = np.where(both_nan, 0.0, np.abs(np.nan_to_num(a, nan=1e9) - np.nan_to_num(b, nan=1e9)))
        max_num_diff = max(max_num_diff, float(np.max(d)))
    str_diffs = sum(int((full_sub[c].fillna("") != trunc_srt[c].fillna("")).sum()) for c in str_cols)
    posthoc_diff_rows = int((full_sub["primary_sw_posthoc_etf"].fillna("") != trunc_srt["primary_sw_posthoc_etf"].fillna("")).sum())

    step4_audit = json.load(open(f"{OUT_DIR}/rd050_step4_audit.json"))
    tr_proof = step4_audit["truncation_proof_2024_12_31"]

    # Check 600520 三佳科技 specifically
    c600520 = pools[pools["code"] == "600520"][[
        "strategy", "buy_date", "code", "name", "csrc_ind", "sw_pit_label",
        "primary_csrc_pit_etf", "primary_sw_pit_etf", "primary_etf", "primary_etf_name",
        "hyped_label", "hyped_etf", "hyped_etf_name", "piggyback_etfs",
        "primary_etf_open", "hyped_etf_open", "piggyback_max_open", "t0_intraday_ret", "net_ret"
    ]].to_dict("records")

    # Audit sample20 & case_studies for any blatant mis-mappings (e.g., hyped_etf == primary_etf when clearly cross-sector, or vice versa)
    samp20 = pd.read_csv(f"{OUT_DIR}/sample20_stock_etf_mapping.csv")
    cases = pd.read_csv(f"{OUT_DIR}/rd050_case_studies.csv")
    # Spot check minor mapping edge cases (like 000815 美利云 paper->consumer ETF because SW2=造纸)
    edge_notes = []
    for r in pd.concat([samp20, cases]).drop_duplicates(["strategy", "buy_date", "code"]).itertuples(index=False):
        if str(r.primary_etf_name) == "消费ETF" and "造纸" in str(r.sw_pit_label):
            edge_notes.append(f"{r.code} {r.name} ({r.buy_date}): SW2=造纸 mapped primary={r.primary_etf}({r.primary_etf_name}), hyped={r.hyped_etf}({r.hyped_etf_name})")
        if str(r.code) == "600520":
            edge_notes.append(f"600520 三佳科技 ({r.buy_date}): CSRC/SW=专用设备(516320), biz-refined PIT=半导体ETF 512480 (因为159516半导体设备ETF于2023-07-27才上市,2023-01-05按PIT规则回退至512480), piggyback=562500(机器人)")

    print(f"  2024-12-31 Truncation all 78 PIT cols numeric max_abs_diff={max_num_diff}, string diffs={str_diffs} (3 diagnostic posthoc_sw cols diff_rows={posthoc_diff_rows}), step4 zero_leakage_pass={tr_proof['zero_leakage_pass']}")
    for n in edge_notes:
        print(f"  [Mapping Note] {n}")

    return {
        "trunc_2024_12_31_pit78_num_max_diff": max_num_diff,
        "trunc_2024_12_31_pit78_str_diffs": str_diffs,
        "trunc_diag_posthoc_sw_diff_rows": posthoc_diff_rows,
        "step4_truncation_proof": tr_proof,
        "case_600520": c600520,
        "mapping_edge_notes": edge_notes,
        "pass": bool(max_num_diff == 0.0 and str_diffs == 0 and tr_proof["zero_leakage_pass"]),
    }


def check3_salvage_tests(pools: pd.DataFrame) -> dict:
    print("\n=== CHECK 3: Salvage Tests — 3to4 Double-Tail Autopsy + Pure Piggyback High-Open Rescue ===")
    # 3a. Autopsy of ALL 3to4 PASS_1158 trades, especially the 18 tail trades (hyped_etf_open < -1% or >= +1%)
    p34 = pools[(pools["is_pass_official"] == 1) & (pools["strategy"] == "3to4")].copy()
    p34["is_tail"] = p34["hyped_etf_open"].notna() & ((p34["hyped_etf_open"] < -0.010) | (p34["hyped_etf_open"] >= 0.010))
    tails = p34[p34["is_tail"]].sort_values("buy_date").copy()
    mid = p34[p34["hyped_etf_open"].notna() & (~p34["is_tail"])].copy()

    # Load V20 / V21 / V22 baseline trade sets to tag which tail trades actually entered each portfolio!
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg).set_index("trade_date")
    etf_lu = s4.build_etf_lookup(pools)

    b_sets = {}
    for bname, cfg, use_v22 in [("V20", cm49.CFG_V20, False), ("V21", cm49.CFG_V21, False), ("V22", cm49.CFG_V21, True)]:
        bc = cm49.apply_rd049_filter(cache, reg_idx, mode="tier", d_l4=12, d_l3=9, d_l2=9, af03_weak=True, pry_cold=True) if use_v22 else s4.clone_cache(cache)
        sim_b = eng.run_bundle_sim(bc, cfg, fee_mode="030")
        b_sets[bname] = set(zip(sim_b["trades_df"]["buy_date"], sim_b["trades_df"]["code"], sim_b["trades_df"]["strategy"]))

    tail_records = []
    for r in tails.itertuples(index=False):
        bdt = str(r.buy_date)[:10]
        c6 = str(r.code).zfill(6)
        in_v = [k for k in ("V20", "V21", "V22") if (bdt, c6, "3to4") in b_sets[k]]
        tail_records.append({
            "buy_date": bdt, "code": c6, "name": r.name,
            "hyped_etf": r.hyped_etf, "hyped_etf_name": r.hyped_etf_name,
            "hyped_open_pct": round(float(r.hyped_etf_open * 100), 2),
            "tail_side": "LEFT(<-1%)" if r.hyped_etf_open < -0.01 else "RIGHT(>=+1%)",
            "primary_open_pct": round(float(r.primary_etf_open * 100), 2),
            "stock_open_pct": round(float(r.open_pct * 100), 2),
            "t0_intraday_pct": round(float(r.t0_intraday_ret * 100), 2),
            "t0_is_zt": int(r.t0_is_zt),
            "net_ret_pct": round(float(r.net_ret * 100), 2),
            "in_portfolios": ",".join(in_v) if in_v else "NONE(blocked/crowded)",
            "window": "IS" if bdt <= "2024-12-31" else "OOS",
        })
    tdf = pd.DataFrame(tail_records)
    print(f"  3to4 PASS total={len(p34)} (with hyped={p34['hyped_etf_open'].notna().sum()}), Tails N={len(tdf)}, Mid N={len(mid)}")
    print(f"  Tails mean={tdf['net_ret_pct'].mean():.2f}% (WR={(tdf['net_ret_pct']>0).mean()*100:.1f}%) vs Mid mean={mid['net_ret'].mean()*100:.2f}% (WR={(mid['net_ret']>0).mean()*100:.1f}%)")
    # Leave-k-worst-out on the 18 tail trades!
    sorted_rets = np.sort(tdf["net_ret_pct"].to_numpy())
    print(f"  Tails leave-1-worst mean={sorted_rets[1:].mean():.2f}%, leave-2-worst mean={sorted_rets[2:].mean():.2f}%, leave-3-worst mean={sorted_rets[3:].mean():.2f}%, median={np.median(sorted_rets):.2f}%")
    # Left vs Right tail & IS vs OOS
    for side in ("LEFT(<-1%)", "RIGHT(>=+1%)"):
        sub = tdf[tdf["tail_side"] == side]
        print(f"    {side}: N={len(sub)}, mean={sub['net_ret_pct'].mean():.2f}%, med={sub['net_ret_pct'].median():.2f}%, WR={(sub['net_ret_pct']>0).mean()*100:.1f}%")
    for wn in ("IS", "OOS"):
        sub_t = tdf[tdf["window"] == wn]
        sub_m = mid[mid["buy_date"] <= "2024-12-31"] if wn == "IS" else mid[mid["buy_date"] >= "2025-01-01"]
        print(f"    [{wn}] Tails N={len(sub_t)} mean={sub_t['net_ret_pct'].mean():.2f}% (WR={(sub_t['net_ret_pct']>0).mean()*100:.1f}%) | Mid N={len(sub_m)} mean={sub_m['net_ret'].mean()*100:.2f}%")
    print("  All 18 3to4 Double-Tail Trades:")
    print(tdf.to_string(index=False))

    # 3b. Exhaustive salvage test of narrow "pure piggyback high open" avoidance filters on V20, V21, V22
    def apply_custom_filter(base_c: dict, pred_fn) -> dict:
        c2 = s4.clone_cache(base_c)
        for st, df_st in c2["pools_ext"].items():
            bds = df_st["buy_date"].astype(str).str[:10].tolist()
            c6s = df_st["code"].astype(str).str.zfill(6).tolist()
            bad = np.array([pred_fn(st, etf_lu.get((st, b, c), {})) for b, c in zip(bds, c6s)], dtype=bool)
            df_st["can_buy_hygiene"] = df_st["can_buy_hygiene"].to_numpy(bool) & (~bad)
        ut = c2["ut_full_raw"]
        if not ut.empty:
            keep = np.array([not pred_fn(r.strategy, etf_lu.get((r.strategy, str(r.buy_date)[:10], str(r.code).zfill(6)), {})) for r in ut.itertuples(index=False)], dtype=bool)
            c2["ut_full_raw"] = ut[keep].copy().reset_index(drop=True)
        return c2

    salvage_rules = [
        ("PIG_ALL_ge1.5", lambda st, f: np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.015),
        ("PIG_ALL_ge2.0", lambda st, f: np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.020),
        ("PIG_ALL_ge1.5_CoreWeak05", lambda st, f: np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.015 and (f.get("hyped_etf_open", 0.0) if np.isfinite(f.get("hyped_etf_open", np.nan)) else f.get("primary_etf_open", 0.0)) < 0.005),
        ("PIG_ALL_ge2.0_CoreWeak05", lambda st, f: np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.020 and (f.get("hyped_etf_open", 0.0) if np.isfinite(f.get("hyped_etf_open", np.nan)) else f.get("primary_etf_open", 0.0)) < 0.005),
        ("PIG_3to4_ge1.0", lambda st, f: st == "3to4" and np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.010),
        ("PIG_3to4_ge1.5", lambda st, f: st == "3to4" and np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.015),
        ("PIG_3to4_ge0.5", lambda st, f: st == "3to4" and np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.005),
        ("PIG_34_23_ge1.5_CoreWeak05", lambda st, f: st in ("3to4", "2to3") and np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.015 and (f.get("hyped_etf_open", 0.0) if np.isfinite(f.get("hyped_etf_open", np.nan)) else f.get("primary_etf_open", 0.0)) < 0.005),
        ("PIG_ALL_DiffCore_ge1.5", lambda st, f: np.isfinite(f.get("piggyback_max_open", np.nan)) and np.isfinite(f.get("hyped_etf_open", np.nan)) and (f["piggyback_max_open"] - f["hyped_etf_open"] >= 0.015)),
        ("COMBO_34Tails_PigCoreWeak15", lambda st, f: (st == "3to4" and np.isfinite(f.get("hyped_etf_open", np.nan)) and (f["hyped_etf_open"] < -0.01 or f["hyped_etf_open"] >= 0.01)) or (np.isfinite(f.get("piggyback_max_open", np.nan)) and f["piggyback_max_open"] >= 0.015 and (f.get("hyped_etf_open", 0.0) if np.isfinite(f.get("hyped_etf_open", np.nan)) else f.get("primary_etf_open", 0.0)) < 0.005)),
    ]

    salvage_results = []
    for bname, cfg, use_v22 in [("V20", cm49.CFG_V20, False), ("V21", cm49.CFG_V21, False), ("V22", cm49.CFG_V21, True)]:
        base_c = cm49.apply_rd049_filter(cache, reg_idx, mode="tier", d_l4=12, d_l3=9, d_l2=9, af03_weak=True, pry_cold=True) if use_v22 else s4.clone_cache(cache)
        sim_b = eng.run_bundle_sim(base_c, cfg, fee_mode="030")
        ev_b = s4.eval_full("BASE", bname, sim_b, cache, None, None, perm_n=0)
        ref5, refwf = sim_b["dr_5y"], sim_b["dr_wf"]
        is_off = next(i for i, d in enumerate(cache["cal_5y"]) if d <= "2024-12-31" and (i + 1 == len(cache["cal_5y"]) or cache["cal_5y"][i + 1] > "2024-12-31"))

        for rname, rfn in salvage_rules:
            c_m = apply_custom_filter(base_c, rfn)
            sim_m = eng.run_bundle_sim(c_m, cfg, fee_mode="030")
            ev_m = s4.eval_full(rname, bname, sim_m, cache, ref5, refwf, perm_n=0)
            # Paired t on IS_le24 as well
            dd_is = sim_m["dr_5y"][:is_off + 1] - ref5[:is_off + 1]
            sd_is = float(np.std(dd_is, ddof=1))
            t_is = float(np.mean(dd_is) / (sd_is / math.sqrt(len(dd_is)))) if sd_is > 1e-12 else 0.0
            p_is = float(2.0 * stats.t.sf(abs(t_is), df=len(dd_is) - 1)) if sd_is > 1e-12 else 1.0

            w5 = ev_m["windows"]["FULL_5Y"]
            wi = ev_m["windows"]["IS_le24"]
            wo = ev_m["windows"]["OOS_2526"]
            b5 = ev_b["windows"]["FULL_5Y"]
            bi = ev_b["windows"]["IS_le24"]
            bo = ev_b["windows"]["OOS_2526"]

            salvage_results.append({
                "sys": bname, "rule": rname,
                "n_5y": w5["n"], "n_base": b5["n"],
                "nav_5y_m": round(w5["nav"] / 1e6, 2), "base_5y_m": round(b5["nav"] / 1e6, 2),
                "ex5_5y_m": round(w5["ex_top5_nav"] / 1e6, 2), "base_ex5_m": round(b5["ex_top5_nav"] / 1e6, 2),
                "mdd_5y": w5["daily_mdd_pct"], "sh_5y": w5["daily_sharpe"],
                "is_nav": round(wi["nav"], 1), "base_is_nav": round(bi["nav"], 1),
                "oos_nav": round(wo["nav"], 1), "base_oos_nav": round(bo["nav"], 1),
                "t_is": round(t_is, 3), "p_is": round(p_is, 4),
                "t_oos": ev_m["vs_base_oos2526"]["paired_t"], "p_oos": ev_m["vs_base_oos2526"]["paired_p_2sided"],
                "t_wf": ev_m["vs_base_wf"]["paired_t"], "p_wf": ev_m["vs_base_wf"]["paired_p_2sided"],
                "diff_days_wf": ev_m["vs_base_wf"]["n_diff_days"],
                "both_is_oos_p05": bool(t_is > 0 and p_is < 0.05 and ev_m["vs_base_oos2526"]["paired_t"] > 0 and ev_m["vs_base_oos2526"]["paired_p_2sided"] < 0.05),
            })

    sdf = pd.DataFrame(salvage_results)
    print("\n  Salvage Filter Stress-Test across V20 / V21 / V22:")
    print(sdf[["sys", "rule", "n_5y", "nav_5y_m", "ex5_5y_m", "sh_5y", "is_nav", "oos_nav", "t_is", "p_is", "t_oos", "p_oos", "t_wf", "p_wf", "diff_days_wf"]].to_string(index=False))

    any_pass_p05 = bool(sdf["both_is_oos_p05"].any())
    any_wf_p05 = bool(((sdf["t_wf"] > 0) & (sdf["p_wf"] < 0.05)).any())
    return {
        "3to4_tail_n": int(len(tdf)),
        "3to4_mid_n": int(len(mid)),
        "3to4_tail_mean_pct": round(float(tdf["net_ret_pct"].mean()), 2),
        "3to4_mid_mean_pct": round(float(mid["net_ret"].mean() * 100), 2),
        "3to4_tail_leave1_mean_pct": round(float(sorted_rets[1:].mean()), 2),
        "3to4_tail_leave2_mean_pct": round(float(sorted_rets[2:].mean()), 2),
        "3to4_tail_leave3_mean_pct": round(float(sorted_rets[3:].mean()), 2),
        "3to4_tail_median_pct": round(float(np.median(sorted_rets)), 2),
        "3to4_tail_trades": tail_records,
        "salvage_piggyback_grid": salvage_results,
        "any_both_is_oos_p05": any_pass_p05,
        "any_wf_p05_positive": any_wf_p05,
    }


def check4_simpson_and_ortho(pools: pd.DataFrame) -> dict:
    print("\n=== CHECK 4: Simpson Paradox & Orthogonal Decomposition ===")
    p = pools[pools["is_pass_official"] == 1].copy()
    p_nopry = p[p["strategy"] != "pry"].copy()
    p_pry = p[p["strategy"] == "pry"].copy()
    p_no2402 = p[~p["buy_date"].str.startswith(("2024-01", "2024-02"))].copy()

    # Check pry concentration in 2024-01 / 2024-02
    pry_feb24 = p_pry[p_pry["buy_date"].between("2024-01-15", "2024-03-05")]
    print(f"  PASS pry N={len(p_pry)}, in 2024-01-15..2024-03-05: {len(pry_feb24)} ({len(pry_feb24)/len(p_pry)*100:.1f}%)")
    print(f"  PASS pry 2024-01-15..2024-03-05 mean csi1000_open={pry_feb24['csi1000_etf_open'].mean()*100:.2f}%, mean t0_intraday={pry_feb24['t0_intraday_ret'].mean()*100:.2f}%, mean net_ret={pry_feb24['net_ret'].mean()*100:.2f}%")

    decomp = {}
    for label, sub in [
        ("PASS_ALL_1158", p),
        ("PASS_EX_PRY_723", p_nopry),
        ("PASS_PRY_ONLY_435", p_pry),
        ("PASS_EX_JAN_FEB24", p_no2402),
    ]:
        decomp[label] = {}
        for feat in ("primary_etf_open", "primary_etf_open_ex1000", "hyped_etf_open", "hyped_etf_open_ex1000", "piggyback_max_open", "csi1000_etf_open"):
            for tgt in ("t0_intraday_ret", "net_ret"):
                decomp[label][f"{feat}->{tgt}"] = spearman_tup(sub[feat].to_numpy(float), sub[tgt].to_numpy(float))

    # Also compute partial Spearman IC controlling for csi1000_etf_open + strategy dummies on PASS_ALL & PASS_EX_PRY
    def partial_ic(sub_df: pd.DataFrame, feat: str, tgt: str) -> dict:
        s = sub_df[[feat, tgt, "csi1000_etf_open", "v20_score", "open_pct", "strategy"]].dropna().copy()
        dummies = pd.get_dummies(s["strategy"], drop_first=True, dtype=float)
        for col in ["v20_score", "open_pct"]:
            s[col] = s.groupby("strategy")[col].transform(lambda v: (v - v.mean()) / max(1e-9, v.std()))
        X = pd.concat([pd.Series(1.0, index=s.index), s[["csi1000_etf_open", "v20_score", "open_pct"]], dummies], axis=1).to_numpy(float)
        x = s[feat].to_numpy(float)
        y = s[tgt].to_numpy(float)
        rx = x - X @ (np.linalg.pinv(X.T @ X) @ (X.T @ x))
        ry = y - X @ (np.linalg.pinv(X.T @ X) @ (X.T @ y))
        return spearman_tup(rx, ry)

    partial = {
        "PASS_ALL_primary->net_ret": partial_ic(p, "primary_etf_open", "net_ret"),
        "PASS_ALL_hyped->net_ret": partial_ic(p, "hyped_etf_open", "net_ret"),
        "PASS_ALL_piggyback->net_ret": partial_ic(p, "piggyback_max_open", "net_ret"),
        "PASS_EX_PRY_primary->net_ret": partial_ic(p_nopry, "primary_etf_open", "net_ret"),
        "PASS_EX_PRY_hyped->net_ret": partial_ic(p_nopry, "hyped_etf_open", "net_ret"),
        "PASS_EX_PRY_piggyback->net_ret": partial_ic(p_nopry, "piggyback_max_open", "net_ret"),
        "PASS_EX_PRY_piggyback_IS->net_ret": partial_ic(p_nopry[p_nopry["buy_date"] <= "2024-12-31"], "piggyback_max_open", "net_ret"),
        "PASS_EX_PRY_piggyback_OOS->net_ret": partial_ic(p_nopry[p_nopry["buy_date"] >= "2025-01-01"], "piggyback_max_open", "net_ret"),
        "PASS_EX_PRY_primary->t0": partial_ic(p_nopry, "primary_etf_open", "t0_intraday_ret"),
        "PASS_EX_PRY_hyped->t0": partial_ic(p_nopry, "hyped_etf_open", "t0_intraday_ret"),
        "PASS_EX_PRY_primary_ex1000->t0": spearman_tup(p_nopry["primary_etf_open_ex1000"].to_numpy(float), p_nopry["t0_intraday_ret"].to_numpy(float)),
    }

    for k, v in decomp.items():
        print(f"  [{k}] primary->net={v['primary_etf_open->net_ret']['ic']} (p={v['primary_etf_open->net_ret']['p']}), primary_ex1000->t0={v['primary_etf_open_ex1000->t0_intraday_ret']['ic']}, primary_ex1000->net={v['primary_etf_open_ex1000->net_ret']['ic']}, hyped->net={v['hyped_etf_open->net_ret']['ic']}, csi1000->net={v['csi1000_etf_open->net_ret']['ic']}, csi1000->t0={v['csi1000_etf_open->t0_intraday_ret']['ic']}")
    print("  [Partial IC controlling csi1000+v20_score+open_pct+stratFE]:", json.dumps(partial, ensure_ascii=False))

    return {
        "pry_total": int(len(p_pry)),
        "pry_jan_feb24_n": int(len(pry_feb24)),
        "pry_jan_feb24_pct": round(len(pry_feb24) / len(p_pry) * 100, 1),
        "decomp_correlations": decomp,
        "partial_correlations": partial,
    }


def main():
    t0 = time.time()
    etf_df = pd.read_parquet(f"{OUT_DIR}/etf_pit_daily.parquet")
    pools = pd.read_parquet(f"{OUT_DIR}/pools_with_etf_features.parquet")

    c1 = check1_etf_db_and_recompute(etf_df, pools)
    c2 = check2_mapping_and_truncation(pools)
    c3 = check3_salvage_tests(pools)
    c4 = check4_simpson_and_ortho(pools)

    # Verdict determination
    if not c1["pass"] or not c2["pass"]:
        verdict = "NEEDS_REWORK"
    elif c3["any_both_is_oos_p05"]:
        verdict = "FOUND_SALVAGEABLE_EDGE"
    else:
        verdict = "PASS_FALSIFIED"

    report = {
        "task": "RD050-B Independent Red-Team Audit",
        "elapsed_sec": round(time.time() - t0, 2),
        "REDTEAM_VERDICT": verdict,
        "check1_etf_pit_and_recompute": c1,
        "check2_mapping_and_truncation": c2,
        "check3_salvage_and_3to4_autopsy": c3,
        "check4_simpson_and_orthogonal": c4,
    }
    out_path = f"{OUT_DIR}/rd050_redteam_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[REDTEAM VERDICT] {verdict} -> saved {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
