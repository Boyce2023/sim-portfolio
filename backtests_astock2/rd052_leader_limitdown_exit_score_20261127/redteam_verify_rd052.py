#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD052-B Independent Red-Team Audit (`redteam_verify_rd052.py`):
  1. Check 1: Anti-lookahead & 5m exact timestamp + liquidity + 2024-12-31 truncation proof
             (10-trade raw `a_daily` + `a_delisted_daily` + `5m` bars recomputation)
  2. Check 2: Outlier & failure mechanisms (`CBL1_Nuke7_T1` Dingxin/Xinlong + `SC_NoShield_60` V22 2-slot)
  3. Check 3: Targeted rescue autopsy (`S3 cbl1 zt_sealed` n=13 leave-out / IS-OOS / deduplication
             + full V22_Champion_7Strat 1-slot & 2-slot @ 0/50bps integration tests)
  4. Check 4: D15 & 7-strategy full-scope parity (1,158 + 37 = 1,195 & 3,927 buyable; MTM/Sharpe/MDD/0-50-100bps)
  5. Check 5: Output `rd052_redteam_audit.json` with `REDTEAM_VERDICT`
Zero yfinance (D12). Zero edits to V20/V21/V22 production files.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import re
import sqlite3
import sys
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
P1A = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual"
P3 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
A_DAILY = f"{SIM}/data/cn_hk_price_db/a_daily.parquet"
A_DELISTED = f"{SIM}/data/cn_hk_price_db/a_delisted_daily.parquet"
ZT_DB = f"{SIM}/data/zt_micro_tape_5y_pit.db"
KPL_JSONL = f"{SIM}/data/kpl_plates_2018_2026_merged.jsonl"

for p in (OUT_DIR, RD038, RD049, P1A, P3):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import _v22_engine as v22
import step1_build_pit_leaders_and_holdings as s1
import step3_exit_scorecard_and_portfolio_sim as s3
import step4_4to5_and_v22_full7_audit as s4


def load_raw_daily_for_codes(c6_list: list[str]) -> pd.DataFrame:
    """Load raw daily bars from a_daily + a_delisted_daily for given 6-digit codes."""
    tickers = []
    for c6 in sorted(set(c6_list)):
        sfx = ".SH" if c6.startswith(("6", "9")) else (".BJ" if c6.startswith(("8", "4", "92")) else ".SZ")
        tickers.append(f"{c6}{sfx}")
    frames = []
    for path in (A_DAILY, A_DELISTED):
        if not os.path.exists(path):
            continue
        dset = ds.dataset(path)
        cols = [c for c in ["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor", "amount"] if c in dset.schema.names]
        tbl = dset.scanner(columns=cols, filter=ds.field("ticker").isin(tickers)).to_table().to_pandas()
        if not tbl.empty:
            tbl["dt"] = tbl["date"].astype(str).str[:10]
            tbl["c6"] = tbl["ticker"].astype(str).str[:6]
            frames.append(tbl)
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["c6", "dt"]).sort_values(["c6", "dt"]).reset_index(drop=True)
    df["prev_close"] = df.groupby("c6")["close"].shift(1)
    # Compute adj_factor from adj_close/close or 1/qfq_factor
    if "adj_close" in df.columns:
        df["adj_calc"] = df["adj_close"] / df["close"]
    else:
        df["adj_calc"] = 1.0
    return df


def run_check1(hold6: pd.DataFrame, hold45: pd.DataFrame, s3_df: pd.DataFrame, bars: dict) -> dict:
    print("[Check 1] Global anti-lookahead, 5m scale parity, 10-case raw recompute & truncation ...", flush=True)
    # 1a. Global self-leader & t_sell > t_ld & sellable checks
    self_leader_violations = {}
    for nm, hdf in [("hold6", hold6), ("hold45", hold45)]:
        for pfx in ("cbl1", "cbl2", "cal", "ind", "mkt"):
            cnt = int((hdf[f"{pfx}_c6"].fillna("") == hdf["c6"]).sum())
            self_leader_violations[f"{nm}_{pfx}"] = cnt

    act3 = s3_df[s3_df["status"].isin(["EXECUTABLE", "UNSELLABLE_LD_SEALED"])].copy()
    same_or_earlier_bar = int((act3["t_sell"] <= act3["t_ld"]).sum())
    exec3 = act3[act3["status"] == "EXECUTABLE"].copy()

    # Check 5m bar high > my_ld_px + 0.005 for all executable rows & check 5m close vs daily close
    exec_sealed_leak = 0
    scale_mismatches = []
    for r in exec3.itertuples(index=False):
        mb = bars.get((r.c6, r.hold_d))
        if mb is not None:
            idx_s = np.searchsorted(mb[:, 0].astype(int), int(r.t_sell))
            if idx_s < len(mb) and mb[idx_s, 2] <= float(r.my_ld_px) + 0.005:
                exec_sealed_leak += 1

    # Check 5m cache close vs hold6/hold45 my_close & leader daily close
    raw_close_map = {}
    for hdf in (hold6, hold45):
        for r in hdf.itertuples(index=False):
            raw_close_map[(r.c6, r.hold_d)] = float(r.my_close)
    for (c6, dt), arr in bars.items():
        if (c6, dt) in raw_close_map and raw_close_map[(c6, dt)] > 0:
            ratio = float(arr[-1, 4]) / raw_close_map[(c6, dt)]
            if abs(ratio - 1.0) > 0.02:
                scale_mismatches.append({"c6": c6, "dt": dt, "bar_close": float(arr[-1, 4]), "daily_close": raw_close_map[(c6, dt)], "ratio": round(ratio, 4)})

    # 1b. Pick 10 cases: 5 required classics + 5 cross-year random executable S3 cases
    classic_specs = [
        ("2to3|2022-06-30|000899", "2022-07-01", "cbl1", "S3"),
        ("1to2|2025-11-27|000078", "2025-11-28", "cbl1", "S3"),
        ("2to3|2024-09-13|600550", "2024-09-18", "cbl1", "S3"),
        ("pry|2024-02-08|603933", "2024-02-27", "cbl1", "S3"),
        ("4to5|SJ114_7f_DtDefer_raw|2025-03-10|002105", "2025-03-11", "cbl1", "S2_AND_S3_0314"),
    ]
    used_codes = {"000899", "000078", "600550", "603933", "002105"}
    rng = np.random.default_rng(20261127)
    rand_specs = []
    for yr in ("2021", "2023", "2024", "2025", "2026"):
        cand = exec3[(exec3["buy_date"].str.startswith(yr)) & (~exec3["c6"].isin(used_codes)) & (exec3["leader_type"].isin(["cbl1", "ind", "cal"]))]
        if cand.empty:
            cand = exec3[(exec3["buy_date"].str.startswith(yr)) & (~exec3["c6"].isin(used_codes))]
        pick = cand.iloc[int(rng.integers(0, len(cand)))]
        used_codes.add(str(pick["c6"]))
        rand_specs.append((str(pick["trade_uid"]), str(pick["hold_d"]), str(pick["leader_type"]), "S3"))

    all_10 = classic_specs + rand_specs

    # Load raw daily & KPL & ZT DB for these 10 cases
    need_codes = set()
    case_meta = []
    for uid, hdt, ltype, mode in all_10:
        if uid.startswith("4to5|"):
            row_h = hold45[(hold45["trade_uid"] == uid) & (hold45["hold_d"] == hdt)].iloc[0]
            row_h3 = hold45[(hold45["trade_uid"] == uid) & (hold45["hold_d"] == "2025-03-14")].iloc[0]
            lc6_s2 = str(row_h["cbl1_c6"])
            lc6_s3 = str(row_h3["cbl1_c6"])
            need_codes.update([str(row_h["c6"]), lc6_s2, lc6_s3])
            case_meta.append((uid, hdt, ltype, mode, row_h, row_h3))
        else:
            row_h = hold6[(hold6["trade_uid"] == uid) & (hold6["hold_d"] == hdt)].iloc[0]
            row_s3 = s3_df[(s3_df["trade_uid"] == uid) & (s3_df["hold_d"] == hdt) & (s3_df["leader_type"] == ltype)].iloc[0]
            need_codes.update([str(row_h["c6"]), str(row_s3["leader_c6"])])
            case_meta.append((uid, hdt, ltype, mode, row_h, row_s3))

    raw_daily = load_raw_daily_for_codes(list(need_codes))
    rd_map = {(r.c6, r.dt): r for r in raw_daily.itertuples(index=False)}

    # Load KPL & ZT for d-1 verification
    conn = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_tbl = pd.read_sql("SELECT trade_date, sec_code, board_count, plate_name FROM zt_micro_tape", conn)
    conn.close()
    zt_set = {(str(r.trade_date)[:10], str(r.sec_code).zfill(6)): (int(r.board_count or 1), str(r.plate_name or "")) for r in zt_tbl.itertuples(index=False)}

    kpl_by_dt = {}
    with open(KPL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            kpl_by_dt[str(o["date"])[:10]] = o.get("plates", [])

    samples_10 = []
    max_ret_recomp_diff_pp = 0.0
    max_px_recomp_diff = 0.0
    all_10_pass = True

    for uid, hdt, ltype, mode, rh, r_extra in case_meta:
        c6 = str(rh["c6"])
        bd = str(rh["buy_date"])
        d1 = str(rh["d_minus_1"])
        is_20_me = c6.startswith(("30", "68"))
        my_rd_d = rd_map.get((c6, hdt))
        my_rd_b = rd_map.get((c6, bd))

        if mode == "S2_AND_S3_0314":
            # Verify 2025-03-11 S2 nuke (京城股份) AND 2025-03-14 S3 intraday LD (襄阳轴承)
            lc6_2 = str(rh["cbl1_c6"])
            l2_d = rd_map[(lc6_2, hdt)]
            l2_opn_pct = round((float(l2_d.open) / float(l2_d.prev_close) - 1.0) * 100.0, 2)
            # Also check S3 on 2025-03-14
            h3 = r_extra
            lc6_3 = str(h3["cbl1_c6"])
            d3 = str(h3["hold_d"])
            d3_prev = str(h3["d_minus_1"])
            l3_d = rd_map[(lc6_3, d3)]
            l3_ld_px, _ = s1.calc_ld_zt_px(float(l3_d.prev_close), lc6_3.startswith(("30", "68")), lc6_3.startswith(("8", "4", "92")), False)
            lb3 = bars[(lc6_3, d3)]
            hm3 = lb3[:, 3] <= l3_ld_px + 0.005
            t_ld3 = int(lb3[int(np.argmax(hm3)), 0]) if hm3.any() else -1
            # On 2025-03-14, 信隆健康 itself opened at limit down (-10.00%)
            my_d3 = rd_map[(c6, d3)]
            my_d3_ld, _ = s1.calc_ld_zt_px(float(my_d3.prev_close), is_20_me, False, False)
            mb3 = bars.get((c6, d3))
            # Check S2 return recomputation from a_daily
            my_d_s2 = rd_map[(c6, hdt)]
            recomp_s2_ret = ((float(my_d_s2.open) * float(my_d_s2.adj_calc) / (float(rh["buy_price"]) * float(my_rd_b.adj_calc))) * 0.997 - 1.0)
            s2_diff_pp = abs(recomp_s2_ret - float(rh["my_ret_open_030"])) * 100.0
            max_ret_recomp_diff_pp = max(max_ret_recomp_diff_pp, s2_diff_pp)
            d1_zt_ok = (d1, lc6_2) in zt_set and (d3_prev, lc6_3) in zt_set
            ok = (lc6_2 != c6) and (lc6_3 != c6) and d1_zt_ok and (s2_diff_pp < 0.05) and (t_ld3 > 0)
            all_10_pass = all_10_pass and ok
            samples_10.append({
                "trade_uid": uid, "name": str(rh["name"]), "event_date": f"{hdt}(S2)/{d3}(S3)",
                "leader_type": "cbl1", "leader_c6": f"{lc6_2}/{lc6_3}",
                "leader_d1_zt_verified": d1_zt_ok, "leader_excludes_self": (lc6_2 != c6 and lc6_3 != c6),
                "s2_leader_open_pct_raw": l2_opn_pct, "s2_ret_recomp_diff_pp": round(s2_diff_pp, 4),
                "s3_0314_leader_t_ld": t_ld3, "my_0314_open_is_ld": bool(my_d3.open <= my_d3_ld + 0.005),
                "pass": ok,
            })
            continue

        rs3 = r_extra
        lc6 = str(rs3["leader_c6"])
        l_rd_d = rd_map.get((lc6, hdt))
        l_rd_d1 = rd_map.get((lc6, d1))
        assert l_rd_d is not None and my_rd_d is not None and my_rd_b is not None, f"Missing raw daily for {uid}"

        # 1) Leader excludes self & strictly d-1 known (per leader type definition)
        excl_self = (lc6 != c6)
        l_is_20 = lc6.startswith(("30", "68"))
        l_is_30 = lc6.startswith(("8", "4", "92"))
        l_d1_ld, l_d1_zt = s1.calc_ld_zt_px(float(l_rd_d1.prev_close), l_is_20, l_is_30, False) if l_rd_d1 else (np.nan, np.nan)
        if ltype == "cal":
            # cal = KPL plate peer within [d-3, d-1] by d-1 turnover
            cal_dts = sorted([dt_k for dt_k in kpl_by_dt if dt_k <= d1])[-3:]
            d1_zt_ok = any(
                str(s[0]).zfill(6) == lc6
                for dt_k in cal_dts
                for p_ent in kpl_by_dt.get(dt_k, [])
                for s in p_ent.get("stocks", [])
            )
        elif ltype == "ind":
            # ind = CSRC industry ZT within [d-5, d-1]
            ind_dts = sorted([dt_k for dt_k in kpl_by_dt if dt_k <= d1])[-5:]
            d1_zt_ok = any((dt_k, lc6) in zt_set for dt_k in ind_dts) or (l_rd_d1 is not None and float(l_rd_d1.close) >= l_d1_zt - 0.005)
        else:
            d1_zt_ok = ((d1, lc6) in zt_set) or (l_rd_d1 is not None and float(l_rd_d1.close) >= l_d1_zt - 0.005)

        # 2) Recompute leader ld_px from a_daily d-1 close & find t_ld in 5m bars
        l_ld_px_raw, _ = s1.calc_ld_zt_px(float(l_rd_d.prev_close), l_is_20, l_is_30, False)
        lb = bars[(lc6, hdt)]
        hm = lb[:, 3] <= l_ld_px_raw + 0.005
        hi_idx = int(np.argmax(hm)) if hm.any() else int(np.argmin(lb[:, 3]))
        t_ld_recomp = int(lb[hi_idx, 0])
        t_ld_match = (t_ld_recomp == int(rs3["t_ld"]))

        # 3) Strictly next bar t_sell > t_ld
        mb = bars[(c6, hdt)]
        m_hh = mb[:, 0].astype(int)
        pos_nxt = int(np.searchsorted(m_hh, t_ld_recomp + 1))
        t_sell_recomp = int(m_hh[pos_nxt])
        t_sell_strict_gt = (t_sell_recomp > t_ld_recomp) and (t_sell_recomp == int(rs3["t_sell"]))

        # 4) Liquidity check & return recomputation from raw a_daily adj_calc
        bar_nxt = mb[pos_nxt]
        my_ld_px_raw, _ = s1.calc_ld_zt_px(float(my_rd_d.prev_close), is_20_me, False, False)
        sellable_raw = float(bar_nxt[2]) > my_ld_px_raw + 0.005
        px_mid_raw = 0.5 * (float(bar_nxt[1]) + float(bar_nxt[4]))
        px_diff = abs(px_mid_raw - float(rs3["px_next_mid"]))
        max_px_recomp_diff = max(max_px_recomp_diff, px_diff)

        if str(rh["strategy"]) == "20cm":
            ret_recomp = ((px_mid_raw * float(my_rd_d.adj_calc) / float(rh["buy_price"])) * 0.997 - 1.0)
        else:
            ret_recomp = ((px_mid_raw * float(my_rd_d.adj_calc) / (float(rh["buy_price"]) * float(my_rd_b.adj_calc))) * 0.997 - 1.0)
        ret_diff_pp = abs(ret_recomp - float(rs3["s3_mid_0bps"])) * 100.0
        max_ret_recomp_diff_pp = max(max_ret_recomp_diff_pp, ret_diff_pp)

        ok = excl_self and d1_zt_ok and t_ld_match and t_sell_strict_gt and sellable_raw and (px_diff < 0.02) and (ret_diff_pp < 0.15)
        all_10_pass = all_10_pass and ok
        samples_10.append({
            "trade_uid": uid, "name": str(rh["name"]), "event_date": hdt,
            "leader_type": ltype, "leader_c6": lc6, "leader_name": str(rs3["leader_name"]),
            "leader_excludes_self": excl_self, "leader_d1_zt_verified": d1_zt_ok,
            "leader_ld_px_raw": l_ld_px_raw, "t_ld_recomp": t_ld_recomp, "t_ld_parquet": int(rs3["t_ld"]),
            "t_sell_recomp": t_sell_recomp, "t_sell_gt_t_ld": t_sell_strict_gt,
            "my_ld_px_raw": my_ld_px_raw, "bar_nxt_high": round(float(bar_nxt[2]), 3), "sellable_raw": sellable_raw,
            "px_mid_recomp": round(px_mid_raw, 4), "px_mid_parquet": round(float(rs3["px_next_mid"]), 4),
            "s3_ret_recomp_pct": round(ret_recomp * 100.0, 2), "s3_ret_parquet_pct": round(float(rs3["s3_mid_0bps"]) * 100.0, 2),
            "ret_diff_pp": round(ret_diff_pp, 4), "pass": ok,
        })

    # 1c. Truncation proofs verification
    tp1 = json.load(open(f"{OUT_DIR}/rd052_step1_truncation_proof.json"))
    tp3 = json.load(open(f"{OUT_DIR}/rd052_portfolio_audit.json"))["truncation_proof_step3"]
    tp4 = json.load(open(f"{OUT_DIR}/rd052_4to5_and_v22_audit.json"))["truncation_proof_4to5_7strat"]

    # Independent check of _trunc_holding_days_20241231.parquet vs full hold6
    tr_pq = pd.read_parquet(f"{OUT_DIR}/_trunc_holding_days_20241231.parquet")
    f_sub = hold6[(hold6["buy_date"] <= "2024-12-31") & (hold6["hold_d"] <= "2024-12-31")].sort_values(["trade_uid", "hold_d"]).reset_index(drop=True)
    t_sub = tr_pq.sort_values(["trade_uid", "hold_d"]).reset_index(drop=True)
    num_cols = [c for c in f_sub.columns if pd.api.types.is_numeric_dtype(f_sub[c])]
    indep_trunc_num_diff = max(float(np.max(np.abs(f_sub[c].fillna(-9e5).to_numpy(float) - t_sub[c].fillna(-9e5).to_numpy(float)))) for c in num_cols)

    passed = (
        all(v == 0 for v in self_leader_violations.values())
        and same_or_earlier_bar == 0
        and exec_sealed_leak == 0
        and len(scale_mismatches) == 0
        and all_10_pass
        and tp1["zero_leakage_pass"] and tp3["zero_leakage_pass"] and tp4["zero_leakage_pass"]
        and indep_trunc_num_diff == 0.0
    )
    return {
        "pass": passed,
        "self_leader_violations": self_leader_violations,
        "s3_same_or_earlier_bar_count": same_or_earlier_bar,
        "s3_exec_sealed_ld_leak": exec_sealed_leak,
        "bars_5m_scale_mismatches_gt2pct": scale_mismatches,
        "samples_10_all_pass": all_10_pass,
        "samples_10_max_px_diff": round(max_px_recomp_diff, 5),
        "samples_10_max_ret_diff_pp": round(max_ret_recomp_diff_pp, 5),
        "samples_10_details": samples_10,
        "truncation_20241231": {
            "step1_max_diff": tp1["max_abs_diff_numeric"],
            "indep_recheck_max_diff": indep_trunc_num_diff,
            "step3_exit_mismatches": tp3["exit_decision_mismatches"],
            "step3_max_ret_diff": tp3["max_exit_ret_diff"],
            "step3_v22_mtm_diff": tp3["v22_daily_mtm_max_abs_diff_pre_cutoff"],
            "step4_4to5_max_diff": tp4["max_4to5_feature_diff"],
            "step4_wf_mismatches": tp4["wf_exit_mismatches"],
            "step4_wf_max_ret_diff": tp4["wf_max_ret_diff"],
        },
    }


def run_check2(ev6: pd.DataFrame, hold45: pd.DataFrame, bars: dict, p7_audit: dict, p_audit: dict) -> dict:
    print("[Check 2] Verifying CBL1_Nuke7_T1 Dingxin/Xinlong outlier & SC_NoShield_60 V22 2-slot ...", flush=True)
    # 2a. CBL1_Nuke7_T1 all triggers in official_1158 + 4to5 SJ114_7f_DtDefer
    ev_pass6 = ev6[ev6["is_pass_official"] == 1].copy()
    ev_45 = s3.compute_exit_scorecard_events(hold45[hold45["variant"] == "SJ114_7f_DtDefer_raw"].copy(), bars)
    ev_7 = pd.concat([ev_pass6, ev_45], ignore_index=True)

    m_nuke = ev_7[ev_7["is_cbl1_nuke7_t1"] & ev_7["sellable_0925"]].copy()
    m_nuke["delta_0_pp"] = (m_nuke["ret_0925_030"] - m_nuke["orig_net_ret_030"]) * 100.0
    m_nuke["delta_50_pp"] = (((1.0 + m_nuke["ret_0925_030"]) * 0.995 - 1.0) - m_nuke["orig_net_ret_030"]) * 100.0

    nuke6 = m_nuke[m_nuke["strategy"] != "4to5"]
    nuke6_ex_dingxin = nuke6[nuke6["c6"] != "603421"]
    nuke7_ex_dingxin = m_nuke[m_nuke["c6"] != "603421"]

    # Check whether 603421 (2024-12-23) is in V20/V21 vs V22_Tier/V22_R2D/V22_Champion_7Strat
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_tier = cm49.apply_rd049_filter(cache, reg_idx, mode="tier", d_l4=12.0, d_l3=9.0, d_l2=9.0, af03_weak=True, pry_cold=True)
    c_r2d = cm49.apply_rd049_filter(cache, reg_idx, mode="runion", r0=38.0, rk=12.0, raf=45.0, af03_weak=True, pry_cold=True)
    c_champ = v22.apply_v22_modifications(cache, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)

    dingxin_in_sys = {}
    for sn, c_obj, cfg in [("V20", cache, cm49.CFG_V20), ("V21", cache, cm49.CFG_V21), ("V22_Tier", c_tier, cm49.CFG_V21), ("V22_R2D", c_r2d, cm49.CFG_V21)]:
        sim = eng.run_bundle_sim(c_obj, cfg, fee_mode="030")
        tr = sim["trades_df"]
        p6 = sim["pool6"]
        dingxin_in_sys[sn] = {
            "in_pool6": bool(((p6["code"] == "603421") & (p6["buy_date"] == "2024-12-23")).any()),
            "in_trades_1s": bool(((tr["code"] == "603421") & (tr["buy_date"] == "2024-12-23")).any()),
        }
    with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        raw45_sj7f = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]
    sim_ch1 = v22.run_v22_sim(c_champ, v22.CFG_V21, raw_4to5_df=raw45_sj7f, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
    sim_ch2 = s4.run_v22_7strat_dual_slot(c_champ, raw45_sj7f, pos_mode="Pos5")
    dingxin_in_sys["V22_Champion_7Strat"] = {
        "in_trades_1s": bool(((sim_ch1["trades_df"]["code"] == "603421") & (sim_ch1["trades_df"]["buy_date"] == "2024-12-23")).any()),
        "in_trades_2s": bool(((sim_ch2["trades_df"]["code"] == "603421") & (sim_ch2["trades_df"]["buy_date"] == "2024-12-23")).any()),
        "xinlong_in_1s": bool(((sim_ch1["trades_df"]["code"] == "002105") & (sim_ch1["trades_df"]["buy_date"] == "2025-03-10")).any()),
        "xinlong_in_2s": bool(((sim_ch2["trades_df"]["code"] == "002105") & (sim_ch2["trades_df"]["buy_date"] == "2025-03-10")).any()),
    }

    # 2b. Verify SC_NoShield_60 in V22_Champion_7Strat 2-Slot & list modified trades
    em_ns60 = s3.resolve_rule_exit_for_trades(ev_7, "SC_NoShield_60", extra_slip_bps=0.0)
    em_6 = {k: v for k, v in em_ns60.items() if not k.startswith("4to5|")}
    em_45 = {f"{k.split('|')[2]}|{k.split('|')[3]}": v for k, v in em_ns60.items() if k.startswith("4to5|")}
    c_mod = s3.patch_cache_with_exits(c_champ, em_6)
    r45_mod = s4.patch_raw_4to5_with_exits(raw45_sj7f, em_45)
    sim_ns2 = s4.run_v22_7strat_dual_slot(c_mod, r45_mod, pos_mode="Pos5")
    m_ns2 = s3.compute_d15_metrics(sim_ns2, c_champ, ref_dr_5y=sim_ch2["dr_5y"], slot_weight=0.5)

    # Identify exact modified trades in 2-slot locked overlap
    tr_base2 = sim_ch2["trades_df"].copy()
    ns60_mods_in_2s = []
    for r in tr_base2.itertuples(index=False):
        uid = f"{r.strategy}|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}"
        k45 = f"{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}"
        hit = em_6.get(uid) if r.strategy != "4to5" else em_45.get(k45)
        if hit is not None:
            ned, neh, nnr = hit
            ed, eh = str(r.exit_date)[:10], int(r.exit_hhmm)
            if (ned < ed) or (ned == ed and neh < eh):
                ns60_mods_in_2s.append({
                    "strategy": r.strategy, "buy_date": str(r.buy_date)[:10], "code": str(r.code).zfill(6),
                    "orig_ed": ed, "new_ed": ned, "orig_ret_pct": round(float(r.net_ret) * 100.0, 2),
                    "new_ret_pct": round(nnr * 100.0, 2), "delta_pp": round((nnr - float(r.net_ret)) * 100.0, 2),
                })

    v22_ns = p7_audit["v22_7strat_portfolio"]["V22_Champion_7Strat"]["SC_NoShield_60_0bps"]["TableB_Dynamic_2Slot"]
    v22_base = p7_audit["v22_7strat_portfolio"]["V22_Champion_7Strat"]["BASELINE"]["TableB_Dynamic_2Slot"]
    v20_nk = p_audit["portfolio_detail"]["V20"]["CBL1_Nuke7_T1_0bps"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"]
    v20_bs = p_audit["portfolio_detail"]["V20"]["BASELINE"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"]

    return {
        "cbl1_nuke7_t1": {
            "n_6strat": int(len(nuke6)),
            "mean_delta_6strat_0bps_pp": round(float(nuke6["delta_0_pp"].mean()), 2),
            "mean_delta_6strat_ex_dingxin_0bps_pp": round(float(nuke6_ex_dingxin["delta_0_pp"].mean()), 2),
            "n_7strat": int(len(m_nuke)),
            "mean_delta_7strat_0bps_pp": round(float(m_nuke["delta_0_pp"].mean()), 2),
            "mean_delta_7strat_ex_dingxin_0bps_pp": round(float(nuke7_ex_dingxin["delta_0_pp"].mean()), 2),
            "v20_1s_nav_base_vs_nuke7": [v20_bs, v20_nk],
            "dingxin_and_xinlong_presence": dingxin_in_sys,
            "all_13_triggers": [
                {
                    "trade_uid": r.trade_uid, "strategy": r.strategy, "buy_date": r.buy_date, "code": r.c6, "name": r.name,
                    "orig_ret_pct": round(float(r.orig_net_ret_030) * 100.0, 2),
                    "new_ret_0bps_pct": round(float(r.ret_0925_030) * 100.0, 2),
                    "delta_0bps_pp": round(float(r.delta_0_pp), 2),
                }
                for r in m_nuke.sort_values("delta_0_pp", ascending=False).itertuples(index=False)
            ],
        },
        "sc_noshield_60_v22_2slot": {
            "base_is_oos_y26": [v22_base["IS_le24"]["nav"], v22_base["OOS_2526"]["nav"], v22_base["Y2026"]["nav"]],
            "noshield_is_oos_y26": [v22_ns["IS_le24"]["nav"], v22_ns["OOS_2526"]["nav"], v22_ns["Y2026"]["nav"]],
            "indep_recalc_match": (abs(m_ns2["OOS_2526"]["nav"] - v22_ns["OOS_2526"]["nav"]) < 1e-3),
            "vs_base_5y": v22_ns["vs_base_5y"],
            "n_base_trades_modified": len(ns60_mods_in_2s),
            "modified_trades_in_base2s": ns60_mods_in_2s,
        },
    }


def run_check3_salvage(hold6: pd.DataFrame, hold45: pd.DataFrame, s3_df: pd.DataFrame, ev6: pd.DataFrame, bars: dict) -> dict:
    print("[Check 3] Targeted rescue autopsy: 13 S3 CBL1 ZT_SEALED & narrow salvage rules in V22_Champion_7Strat ...", flush=True)
    # 3a. Exact 13 cases from S3 cbl1 zt_sealed
    cbl1_act = s3_df[(s3_df["leader_type"] == "cbl1") & (s3_df["status"].isin(["EXECUTABLE", "UNSELLABLE_LD_SEALED"]))].sort_values(["trade_uid", "hold_d", "t_ld"]).groupby("trade_uid", as_index=False).first()
    zt13 = cbl1_act[cbl1_act["is_zt_at_tld"]].copy()
    zt13["delta_0_pp"] = (zt13["s3_mid_0bps"] - zt13["net_ret_orig"]) * 100.0
    zt13["delta_50_pp"] = (zt13["s3_mid_50bps"] - zt13["net_ret_orig"]) * 100.0
    zt13 = zt13.sort_values("delta_0_pp", ascending=False).reset_index(drop=True)

    def _stats_df(df_s: pd.DataFrame) -> dict:
        if df_s.empty:
            return {"n": 0}
        d0 = df_s["delta_0_pp"].to_numpy(float)
        d50 = df_s["delta_50_pp"].to_numpy(float)
        t0, p0 = stats.ttest_1samp(d0, 0.0) if len(d0) >= 2 else (0.0, 1.0)
        t50, p50 = stats.ttest_1samp(d50, 0.0) if len(d50) >= 2 else (0.0, 1.0)
        return {
            "n": int(len(df_s)),
            "mean_0bps_pp": round(float(d0.mean()), 2),
            "med_0bps_pp": round(float(np.median(d0)), 2),
            "mean_50bps_pp": round(float(d50.mean()), 2),
            "med_50bps_pp": round(float(np.median(d50)), 2),
            "win_pct_0bps": round(float((d0 > 0).mean() * 100.0), 1),
            "t_0bps": round(float(t0), 3), "p_0bps": round(float(p0), 4),
            "t_50bps": round(float(t50), 3), "p_50bps": round(float(p50), 4),
        }

    # Note: 603933 睿能科技 appears twice (buy 2024-02-07 & 2024-02-08) on the SAME 2024-02-27 event!
    zt13_ex_top1 = zt13.iloc[1:]  # ex 睿能科技(02-08)
    zt13_ex_top2 = zt13.iloc[2:]  # ex 睿能科技(02-08) & 杭齿前进
    zt13_ex_rn_hc = zt13[~zt13["c6"].isin(["603933", "601177"])]  # ex BOTH 睿能科技 + 杭齿前进 (n=10)
    zt13_dedup_event = zt13.sort_values("buy_date").drop_duplicates(["c6", "hold_d"], keep="first")
    zt13_dedup_ex2 = zt13_dedup_event.sort_values("delta_0_pp", ascending=False).iloc[2:]

    autopsy_13 = {
        "all_13": _stats_df(zt13),
        "leave_top1_ex_ruineng0208_n12": _stats_df(zt13_ex_top1),
        "leave_top2_ex_ruineng0208_hangchi_n11": _stats_df(zt13_ex_top2),
        "leave_both_ruineng_and_hangchi_n10": _stats_df(zt13_ex_rn_hc),
        "dedup_by_stock_event_n12": _stats_df(zt13_dedup_event),
        "dedup_leave_top2_n10": _stats_df(zt13_dedup_ex2),
        "is_le24": _stats_df(zt13[zt13["buy_date"] <= "2024-12-31"]),
        "oos_2526": _stats_df(zt13[zt13["buy_date"] >= "2025-01-01"]),
        "is_le24_ex_ruineng_n7": _stats_df(zt13[(zt13["buy_date"] <= "2024-12-31") & (zt13["c6"] != "603933")]),
        "oos_2526_ex_hangchi_n2": _stats_df(zt13[(zt13["buy_date"] >= "2025-01-01") & (zt13["c6"] != "601177")]),
        "cases": [
            {
                "trade_uid": r.trade_uid, "strategy": r.strategy, "buy_date": r.buy_date, "exit_date": r.exit_date,
                "hold_d": r.hold_d, "c6": r.c6, "name": r.name, "leader_c6": r.leader_c6, "leader_name": r.leader_name,
                "t_ld": int(r.t_ld), "t_sell": int(r.t_sell),
                "orig_ret_pct": round(float(r.net_ret_orig) * 100.0, 2),
                "s3_0bps_pct": round(float(r.s3_mid_0bps) * 100.0, 2),
                "s3_50bps_pct": round(float(r.s3_mid_50bps) * 100.0, 2),
                "delta_0bps_pp": round(float(r.delta_0_pp), 2),
                "delta_50bps_pp": round(float(r.delta_50_pp), 2),
                "window": "IS" if r.buy_date <= "2024-12-31" else "OOS",
            }
            for r in zt13.itertuples(index=False)
        ],
    }

    # Check if any 4to5 SJ114_7f_DtDefer trade is ZT_SEALED during S3 CBL1 intraday LD
    h45_sj = hold45[hold45["variant"] == "SJ114_7f_DtDefer_raw"].copy()
    ev_45 = s3.compute_exit_scorecard_events(h45_sj, bars)
    zt45 = ev_45[ev_45["cbl1_intra_hit"] & ev_45["sellable_5m"] & ev_45["my_zt_at_tld"]]
    autopsy_13["n_4to5_sj114_cbl1_zt_at_tld"] = int(len(zt45))

    # 3b. Run narrow salvage rules inside V22_Champion_7Strat (1-Slot & 2-Slot, 0bps & 50bps)
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache_base = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_champ = v22.apply_v22_modifications(cache_base, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        raw45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]

    ev_sys = pd.concat([ev6, ev_45], ignore_index=True)
    base_1s = v22.run_v22_sim(c_champ, v22.CFG_V21, raw_4to5_df=raw45, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
    base_2s = s4.run_v22_7strat_dual_slot(c_champ, raw45, pos_mode="Pos5")
    ref_1s, ref_2s = base_1s["dr_5y"], base_2s["dr_5y"]
    oos_pos = [i for i, d in enumerate(c_champ["cal_5y"]) if d >= "2025-01-01"]

    def _build_salv_map(kind: str, bps: float) -> dict[str, tuple[str, int, float]]:
        slip = bps / 10000.0
        out = {}
        if kind.startswith("S3_CBL1_ZT"):
            sub = ev_sys[ev_sys["cbl1_intra_hit"] & ev_sys["sellable_5m"] & ev_sys["my_zt_at_tld"]].copy()
            if kind == "S3_CBL1_ZT_3to4":
                sub = sub[sub["strategy"] == "3to4"]
            elif kind == "S3_CBL1_ZT_Ex2to3":
                sub = sub[sub["strategy"] != "2to3"]
            for uid, grp in sub.sort_values(["trade_uid", "hold_d"]).groupby("trade_uid", sort=False):
                r = grp.iloc[0]
                out[uid] = (str(r["hold_d"]), int(r["t_sell"]), float((1.0 + float(r["ret_5m_030"])) * (1.0 - slip) - 1.0))
            return out
        if kind == "S3_CBL1_NonZT_Strong":
            sub = ev_sys[ev_sys["cbl1_intra_hit"] & ev_sys["sellable_5m"] & (~ev_sys["my_zt_at_tld"]) & (ev_sys["my_ret_at_tld"] >= 2.0)]
            for uid, grp in sub.sort_values(["trade_uid", "hold_d"]).groupby("trade_uid", sort=False):
                r = grp.iloc[0]
                out[uid] = (str(r["hold_d"]), int(r["t_sell"]), float((1.0 + float(r["ret_5m_030"])) * (1.0 - slip) - 1.0))
            return out
        if kind == "S2_CBL1_Nuke7_Ex4to5":
            em = s3.resolve_rule_exit_for_trades(ev_sys, "CBL1_Nuke7_T1", extra_slip_bps=bps)
            return {k: v for k, v in em.items() if not k.startswith("4to5|")}
        if kind == "S2_CBL1_Nuke7_3to4Only":
            em = s3.resolve_rule_exit_for_trades(ev_sys, "CBL1_Nuke7_T1", extra_slip_bps=bps)
            return {k: v for k, v in em.items() if k.startswith("3to4|")}
        if kind == "SC_Full_60_3to4Only":
            em = s3.resolve_rule_exit_for_trades(ev_sys, "SC_Full_60", extra_slip_bps=bps)
            return {k: v for k, v in em.items() if k.startswith("3to4|")}
        if kind == "SC_Full_60_3to4HighOnly":
            em = s3.resolve_rule_exit_for_trades(ev_sys, "SC_Full_60", extra_slip_bps=bps)
            return {k: v for k, v in em.items() if k.startswith(("3to4|", "high|"))}
        raise ValueError(kind)

    salv_specs = [
        ("S3_CBL1_ZT_All", 0.0), ("S3_CBL1_ZT_All", 50.0),
        ("S3_CBL1_ZT_3to4", 0.0), ("S3_CBL1_ZT_3to4", 50.0),
        ("S3_CBL1_ZT_Ex2to3", 0.0), ("S3_CBL1_ZT_Ex2to3", 50.0),
        ("S3_CBL1_NonZT_Strong", 50.0),
        ("S2_CBL1_Nuke7_Ex4to5", 0.0), ("S2_CBL1_Nuke7_Ex4to5", 50.0),
        ("S2_CBL1_Nuke7_3to4Only", 50.0),
        ("SC_Full_60_3to4Only", 50.0),
        ("SC_Full_60_3to4HighOnly", 50.0),
    ]

    salv_results = []
    for kname, bps in salv_specs:
        em_all = _build_salv_map(kname, bps)
        em_6 = {k: v for k, v in em_all.items() if not k.startswith("4to5|")}
        em_45 = {f"{k.split('|')[2]}|{k.split('|')[3]}": v for k, v in em_all.items() if k.startswith("4to5|")}
        c_mod = s3.patch_cache_with_exits(c_champ, em_6) if em_6 else c_champ
        r45_mod = s4.patch_raw_4to5_with_exits(raw45, em_45) if em_45 else raw45

        sim_a1 = s3.run_locked_buy_sim(base_1s["trades_df"], {**em_6, **{f"4to5|{k}": v for k, v in em_45.items()}}, c_champ)
        m_a1 = s3.compute_d15_metrics(sim_a1, c_champ, ref_dr_5y=ref_1s)
        sim_b1 = v22.run_v22_sim(c_mod, v22.CFG_V21, raw_4to5_df=r45_mod, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
        m_b1 = s3.compute_d15_metrics(sim_b1, c_champ, ref_dr_5y=ref_1s)
        sim_b2 = s4.run_v22_7strat_dual_slot(c_mod, r45_mod, pos_mode="Pos5")
        m_b2 = s3.compute_d15_metrics(sim_b2, c_champ, ref_dr_5y=ref_2s, slot_weight=0.5)

        # Also OOS paired t-test
        dd_oos1 = sim_b1["dr_5y"][oos_pos] - ref_1s[oos_pos]
        sd_o1 = float(np.std(dd_oos1, ddof=1))
        t_o1 = float(np.mean(dd_oos1) / (sd_o1 / math.sqrt(len(dd_oos1)))) if sd_o1 > 1e-12 else 0.0
        p_o1 = float(2.0 * stats.t.sf(abs(t_o1), df=len(dd_oos1) - 1)) if sd_o1 > 1e-12 else 1.0

        dd_oos2 = sim_b2["dr_5y"][oos_pos] - ref_2s[oos_pos]
        sd_o2 = float(np.std(dd_oos2, ddof=1))
        t_o2 = float(np.mean(dd_oos2) / (sd_o2 / math.sqrt(len(dd_oos2)))) if sd_o2 > 1e-12 else 0.0
        p_o2 = float(2.0 * stats.t.sf(abs(t_o2), df=len(dd_oos2) - 1)) if sd_o2 > 1e-12 else 1.0

        salv_results.append({
            "rule": kname, "slip_bps": int(bps), "n_mod_locked_1s": sim_a1["n_modified"],
            "1s_A_5y_nav": m_a1["FULL_5Y"]["nav"], "1s_A_oos_nav": m_a1["OOS_2526"]["nav"], "1s_A_p_5y": m_a1["vs_base_5y"]["paired_p"],
            "1s_B_5y_nav": m_b1["FULL_5Y"]["nav"], "1s_B_ex5_nav": m_b1["FULL_5Y"]["ex_top5_nav"],
            "1s_B_is_nav": m_b1["IS_le24"]["nav"], "1s_B_oos_nav": m_b1["OOS_2526"]["nav"],
            "1s_B_y26_nav": m_b1["Y2026"]["nav"], "1s_B_mdd": m_b1["FULL_5Y"]["mdd_pct"], "1s_B_sharpe": m_b1["FULL_5Y"]["sharpe"],
            "1s_B_t_5y": m_b1["vs_base_5y"]["paired_t"], "1s_B_p_5y": m_b1["vs_base_5y"]["paired_p"],
            "1s_B_t_oos": round(t_o1, 3), "1s_B_p_oos": round(p_o1, 4),
            "2s_B_5y_nav": m_b2["FULL_5Y"]["nav"], "2s_B_ex5_nav": m_b2["FULL_5Y"]["ex_top5_nav"],
            "2s_B_is_nav": m_b2["IS_le24"]["nav"], "2s_B_oos_nav": m_b2["OOS_2526"]["nav"],
            "2s_B_y26_nav": m_b2["Y2026"]["nav"], "2s_B_mdd": m_b2["FULL_5Y"]["mdd_pct"], "2s_B_sharpe": m_b2["FULL_5Y"]["sharpe"],
            "2s_B_t_5y": m_b2["vs_base_5y"]["paired_t"], "2s_B_p_5y": m_b2["vs_base_5y"]["paired_p"],
            "2s_B_t_oos": round(t_o2, 3), "2s_B_p_oos": round(p_o2, 4),
        })

    # Inspect exact baseline trades modified by S3_CBL1_ZT_All (0bps) in V22_Champion_7Strat 1s & 2s
    em_zt0 = _build_salv_map("S3_CBL1_ZT_All", 0.0)
    zt_mods_1s = []
    for r in base_1s["trades_df"].itertuples(index=False):
        uid = f"{r.strategy}|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}"
        if uid in em_zt0 and ((em_zt0[uid][0] < str(r.exit_date)[:10]) or (em_zt0[uid][0] == str(r.exit_date)[:10] and em_zt0[uid][1] < int(r.exit_hhmm))):
            zt_mods_1s.append({"trade_uid": uid, "name": getattr(r, "name", ""), "orig_ed": str(r.exit_date)[:10], "new_ed": em_zt0[uid][0], "orig_ret_pct": round(float(r.net_ret) * 100.0, 2), "new_ret_pct": round(em_zt0[uid][2] * 100.0, 2), "delta_pp": round((em_zt0[uid][2] - float(r.net_ret)) * 100.0, 2)})
    zt_mods_2s = []
    for r in base_2s["trades_df"].itertuples(index=False):
        uid = f"{r.strategy}|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}"
        if uid in em_zt0 and ((em_zt0[uid][0] < str(r.exit_date)[:10]) or (em_zt0[uid][0] == str(r.exit_date)[:10] and em_zt0[uid][1] < int(r.exit_hhmm))):
            zt_mods_2s.append({"trade_uid": uid, "name": getattr(r, "name", ""), "orig_ed": str(r.exit_date)[:10], "new_ed": em_zt0[uid][0], "orig_ret_pct": round(float(r.net_ret) * 100.0, 2), "new_ret_pct": round(em_zt0[uid][2] * 100.0, 2), "delta_pp": round((em_zt0[uid][2] - float(r.net_ret)) * 100.0, 2)})

    return {"zt13_autopsy": autopsy_13, "v22_zt_all_locked_mods_1s": zt_mods_1s, "v22_zt_all_locked_mods_2s": zt_mods_2s, "v22_7strat_salvage_tests": salv_results}


def run_check4_d15_parity(hold6: pd.DataFrame, hold45: pd.DataFrame, p_audit: dict, p7_audit: dict) -> dict:
    print("[Check 4] Full D15 & 7-strategy parity audit (1158+37=1195, 3927 buyable, 0/50/100bps) ...", flush=True)
    n_off6 = int(hold6[hold6["is_pass_official"] == 1]["trade_uid"].nunique())
    n_buy6 = int(hold6["trade_uid"].nunique())
    n_sj45 = int(hold45[hold45["variant"] == "SJ114_7f_DtDefer_raw"]["trade_uid"].nunique())

    # Check DirA interaction on 3to4 in V22_Champion_7Strat
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache_base = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_champ = v22.apply_v22_modifications(cache_base, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    df34_orig = cache_base["pools_ext"]["3to4"].set_index(["buy_date", "code"])
    df34_dira = c_champ["pools_ext"]["3to4"].set_index(["buy_date", "code"])
    common_idx = df34_orig.index.intersection(df34_dira.index)
    dira_later_exits = int((df34_dira.loc[common_idx, "exit_date"].astype(str) > df34_orig.loc[common_idx, "exit_date"].astype(str)).sum())

    # Re-verify CSV vs JSON parity for rd052_portfolio_results.csv & rd052_v22_7strat_portfolio_results.csv
    df_p = pd.read_csv(f"{OUT_DIR}/rd052_portfolio_results.csv")
    df_p7 = pd.read_csv(f"{OUT_DIR}/rd052_v22_7strat_portfolio_results.csv")
    max_csv_json_diff = 0.0
    for r in df_p.itertuples(index=False):
        lbl = f"{r.rule}_{int(r.slip_bps)}bps" if r.rule != "BASELINE" else "BASELINE"
        jval = p_audit["portfolio_detail"][r.system][lbl][r.table][r.window]["nav"]
        max_csv_json_diff = max(max_csv_json_diff, abs(float(r.nav) - float(jval)) / max(1.0, float(jval)))
    for r in df_p7.itertuples(index=False):
        lbl = f"{r.rule}_{int(r.slip_bps)}bps" if r.rule != "BASELINE" else "BASELINE"
        jval = p7_audit["v22_7strat_portfolio"][r.system][lbl][r.table][r.window]["nav"]
        max_csv_json_diff = max(max_csv_json_diff, abs(float(r.nav) - float(jval)) / max(1.0, float(jval)))

    # Independently recompute V22_Champion_7Strat baseline & SC_Full_60_100bps 1S/2S to confirm 0 drift
    with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        raw45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]
    ev6 = pd.read_parquet(f"{OUT_DIR}/rd052_exit_scorecard_events.parquet")
    ev45 = s3.compute_exit_scorecard_events(hold45[hold45["variant"] == "SJ114_7f_DtDefer_raw"].copy(), s3.load_5m_dict())
    ev_sys = pd.concat([ev6, ev45], ignore_index=True)

    em_100 = s3.resolve_rule_exit_for_trades(ev_sys, "SC_Full_60", extra_slip_bps=100.0)
    em_6 = {k: v for k, v in em_100.items() if not k.startswith("4to5|")}
    em_45 = {f"{k.split('|')[2]}|{k.split('|')[3]}": v for k, v in em_100.items() if k.startswith("4to5|")}
    c_mod = s3.patch_cache_with_exits(c_champ, em_6)
    r45_mod = s4.patch_raw_4to5_with_exits(raw45, em_45)
    sim_100_1s = v22.run_v22_sim(c_mod, v22.CFG_V21, raw_4to5_df=r45_mod, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
    sim_100_2s = s4.run_v22_7strat_dual_slot(c_mod, r45_mod, pos_mode="Pos5")
    recomp_1s_nav = round(float(np.prod(1.0 + sim_100_1s["dr_5y"])), 4)
    recomp_2s_nav = round(float(np.prod(1.0 + sim_100_2s["dr_5y"])), 4)
    aud_1s_nav = p7_audit["v22_7strat_portfolio"]["V22_Champion_7Strat"]["SC_Full_60_100bps"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"]
    aud_2s_nav = p7_audit["v22_7strat_portfolio"]["V22_Champion_7Strat"]["SC_Full_60_100bps"]["TableB_Dynamic_2Slot"]["FULL_5Y"]["nav"]

    return {
        "pass": (n_off6 == 1158 and n_buy6 == 3927 and n_sj45 == 37 and dira_later_exits == 0 and max_csv_json_diff < 1e-6 and abs(recomp_1s_nav - aud_1s_nav) / aud_1s_nav < 1e-6 and abs(recomp_2s_nav - aud_2s_nav) < 1e-3),
        "counts": {"official_6strat": n_off6, "buyable_6strat": n_buy6, "sj114_4to5": n_sj45, "official_7strat_total": n_off6 + n_sj45},
        "dirA_later_exits_bug_count": dira_later_exits,
        "csv_vs_json_max_rel_diff": max_csv_json_diff,
        "sc_full_60_100bps_indep_recalc": {"1s_nav": recomp_1s_nav, "1s_audit": aud_1s_nav, "2s_nav": recomp_2s_nav, "2s_audit": aud_2s_nav, "mtm_diff_wf": float(sim_100_1s["mtm_diff_wf"])},
    }


def main():
    t0 = time.time()
    hold6 = pd.read_parquet(f"{OUT_DIR}/rd052_holding_days_pit.parquet")
    hold45 = pd.read_parquet(f"{OUT_DIR}/rd052_4to5_holding_days_pit.parquet")
    s3_df = pd.read_parquet(f"{OUT_DIR}/rd052_scenario3_intraday_5m.parquet")
    ev6 = pd.read_parquet(f"{OUT_DIR}/rd052_exit_scorecard_events.parquet")
    bars = s3.load_5m_dict()
    p_audit = json.load(open(f"{OUT_DIR}/rd052_portfolio_audit.json"))
    p7_audit = json.load(open(f"{OUT_DIR}/rd052_4to5_and_v22_audit.json"))

    c1 = run_check1(hold6, hold45, s3_df, bars)
    c2 = run_check2(ev6, hold45, bars, p7_audit, p_audit)
    c3 = run_check3_salvage(hold6, hold45, s3_df, ev6, bars)
    c4 = run_check4_d15_parity(hold6, hold45, p_audit, p7_audit)

    # Determine Verdict: check whether ANY narrow salvage test beats baseline significantly in BOTH IS and OOS @ 50bps
    any_salvage_pass = False
    for r in c3["v22_7strat_salvage_tests"]:
        if r["slip_bps"] == 50:
            # Must beat baseline in 5Y (p < 0.05) AND OOS (p < 0.05) AND positive delta
            if (r["1s_B_p_5y"] < 0.05 and r["1s_B_t_5y"] > 0 and r["1s_B_p_oos"] < 0.05 and r["1s_B_t_oos"] > 0) or (
                r["2s_B_p_5y"] < 0.05 and r["2s_B_t_5y"] > 0 and r["2s_B_p_oos"] < 0.05 and r["2s_B_t_oos"] > 0
            ):
                any_salvage_pass = True

    if not (c1["pass"] and c4["pass"]):
        verdict = "NEEDS_REWORK"
    elif any_salvage_pass:
        verdict = "FOUND_SALVAGEABLE_EDGE"
    else:
        verdict = "PASS_FALSIFIED"

    audit = s3.sanitize_json({
        "task": "RD052-B Independent Red-Team Audit",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "REDTEAM_VERDICT": verdict,
        "check1_pit_5m_liquidity_truncation": c1,
        "check2_outliers_and_failure_mechanisms": c2,
        "check3_salvage_13zt_and_narrow_rules": c3,
        "check4_d15_and_7strat_parity": c4,
    })
    with open(f"{OUT_DIR}/rd052_redteam_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE RD052-B Red-Team Audit in {time.time()-t0:.1f}s] VERDICT = {verdict}")
    print("Check1 pass:", c1["pass"], "| self_leader:", sum(c1["self_leader_violations"].values()), "| scale_mismatches:", len(c1["bars_5m_scale_mismatches_gt2pct"]), "| 10_samples_pass:", c1["samples_10_all_pass"])
    print("Check2 Nuke7 6s/exDingxin/7s:", c2["cbl1_nuke7_t1"]["mean_delta_6strat_0bps_pp"], c2["cbl1_nuke7_t1"]["mean_delta_6strat_ex_dingxin_0bps_pp"], c2["cbl1_nuke7_t1"]["mean_delta_7strat_0bps_pp"], "| dingxin_in:", c2["cbl1_nuke7_t1"]["dingxin_and_xinlong_presence"])
    print("Check3 ZT13:", c3["zt13_autopsy"]["all_13"], "| exTop2:", c3["zt13_autopsy"]["leave_top2_ex_ruineng0208_hangchi_n11"], "| exBothRN_HC:", c3["zt13_autopsy"]["leave_both_ruineng_and_hangchi_n10"])
    print("Check3 IS vs OOS:", c3["zt13_autopsy"]["is_le24"], c3["zt13_autopsy"]["oos_2526"])
    print("Check3 V22 Salvage Grid:")
    print(pd.DataFrame(c3["v22_7strat_salvage_tests"])[["rule", "slip_bps", "n_mod_locked_1s", "1s_B_5y_nav", "1s_B_oos_nav", "1s_B_p_5y", "2s_B_5y_nav", "2s_B_oos_nav", "2s_B_p_5y"]].to_string(index=False))
    print("Check4 pass:", c4["pass"], c4["counts"], c4["sc_full_60_100bps_indep_recalc"])


if __name__ == "__main__":
    main()
